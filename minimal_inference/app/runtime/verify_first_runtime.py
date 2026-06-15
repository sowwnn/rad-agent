"""Verify-first orchestrator (v1stRad §12).

Replaces agent_runtime.py's dynamic-routing LLM loop with a deterministic
6-cluster pipeline:

    PRE-COMPUTE (offline)
        masks  = TotalSegmentator (pre-computed, not called here)
        probs  = CT-CLIP classifier (pre-computed, loaded from cache)

    VERIFY (2D branch: Claude C1-C3 concurrent; 3D branch: CT-Chat C4-C6 concurrent)
        table  = 18-finding table, one record per disease

    CRITIC
        rule_critic(table)          # 0 API calls
        resolve_conflicts(table)    # 0 API calls
        global_review(table)?       # 0-1 Gemini call if flags exist

    REPORT
        gemini_report(table, extra) # 1 Gemini call

Total: 5 paid calls (3 Claude + 0-1 Gemini review + 1 Gemini report).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.runtime.clusters import (
    CLUSTER_DEFS,
    extract_windowed_pngs,
    get_prompt,
    parse_cluster_response,
    select_slices,
)
from app.runtime.finding_table import FindingTable, Trace
from app.runtime.rule_critic import (
    global_review,
    has_flags,
    resolve_conflicts,
    rule_critic,
)
from app.runtime.routing import ROUTE_BY_KEY

# ── Pre-compute loading ────────────────────────────────────────────────────────────

_CLASSIFIER_PROB_RE = re.compile(
    r"Pathology:\s*([^,]+?),\s*Prediction:\s*\w+,\s*Probability:\s*([0-9]*\.?[0-9]+)"
)


def load_classifier_probs(image_path: str) -> dict[str, float]:
    """Load pre-computed CT-CLIP probabilities from cache file."""
    try:
        from radagent.constants_and_path_utils import PRECOMPUTED_CLASSIFIER
    except ImportError:
        from constants_and_path_utils import PRECOMPUTED_CLASSIFIER

    cache_file = PRECOMPUTED_CLASSIFIER / f"{Path(image_path).stem}.txt"
    if not cache_file.exists():
        return {}
    text = cache_file.read_text(encoding="utf-8")
    probs: dict[str, float] = {}
    for name, value in _CLASSIFIER_PROB_RE.findall(text):
        try:
            probs[name.strip()] = float(value)
        except ValueError:
            continue
    return probs


# ── 2D branch: Claude slice_vqa ────────────────────────────────────────────────────

class SliceVQA:
    """Gemini-based slice VQA for the verify-first pipeline (C1-C3 2D clusters)."""

    def __init__(self) -> None:
        api_key = os.environ.get("GENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GENAI_API_KEY not set")
        from google import genai
        self._client = genai.Client(api_key=api_key)
        self._model = os.environ.get("SLICE_VQA_MODEL", "gemini-2.5-flash")

    def run(self, png_paths: list[str], prompt: str) -> str:
        """Call Gemini with images + prompt. Returns raw text response."""
        from google.genai import types
        parts = []
        for path in png_paths:
            with open(path, "rb") as f:
                parts.append(types.Part.from_bytes(data=f.read(), mime_type="image/png"))
        parts.append(types.Part.from_text(text=prompt))
        response = self._client.models.generate_content(
            model=self._model,
            contents=parts,
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=1024),
        )
        return response.text or ""


async def _run_2d_cluster(
    cluster_id: str,
    ct_path: str,
    table: FindingTable,
    vqa: SliceVQA,
    tmp_dir: Path,
    call_counter: list[int],
) -> None:
    """Run one 2D cluster: extract slices → apply window → call Claude → update table."""
    cdef = CLUSTER_DEFS[cluster_id]
    prompt = get_prompt(cluster_id)

    z_indices = select_slices(ct_path, cdef)
    png_paths = extract_windowed_pngs(ct_path, z_indices, cdef.window, tmp_dir / cluster_id)

    call_counter[0] += 1
    call_id = f"{cluster_id}_slice_vqa_{call_counter[0]:04d}"

    raw_output = await asyncio.get_event_loop().run_in_executor(
        None, vqa.run, png_paths, prompt
    )

    parsed = parse_cluster_response(cluster_id, raw_output)

    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    for key in cdef.disease_keys:
        route = ROUTE_BY_KEY[key]
        entry = parsed.get(key)
        status = "negative"
        evidence = "not identified"
        confidence = 0.5
        if entry:
            status = "positive" if entry["present"] else "negative"
            evidence = entry["evidence"] or ("present" if entry["present"] else "not identified")
            confidence = entry["confidence"]

        trace = Trace(
            tool="slice_vqa",
            cluster=cluster_id,
            window=cdef.window,
            slice_indices=z_indices,
            image_refs=png_paths,
            raw_output=raw_output,
            model=vqa._model,
            tool_call_id=call_id,
            prompt_hash=prompt_hash,
        )
        table.update_from_vqa(
            key,
            status=status,
            evidence=evidence,
            confidence=confidence,
            source="slice_vqa",
            trace=trace,
        )


# ── 3D branch: CT-Chat via MCP ────────────────────────────────────────────────────

async def _run_3d_cluster(
    cluster_id: str,
    ct_path: str,
    table: FindingTable,
    mcp_client: Any,
    call_counter: list[int],
) -> None:
    """Run one 3D cluster: call CT-Chat ct_vqa_tool → update table."""
    cdef = CLUSTER_DEFS[cluster_id]
    prompt = get_prompt(cluster_id)

    call_counter[0] += 1
    call_id = f"{cluster_id}_ct_vqa_{call_counter[0]:04d}"

    try:
        result = await mcp_client.call_tool("ct_vqa_tool", {"query": prompt, "image_path": ct_path})
        # Extract text from CallToolResult; fall back to str() if unexpected shape.
        if result is not None and hasattr(result, "content") and result.content:
            raw_output = result.content[0].text
        elif result is not None and hasattr(result, "data") and isinstance(result.data, dict):
            raw_output = result.data.get("outputs", str(result))
        else:
            raw_output = str(result) if result is not None else ""
        # CT-Chat wraps its answer in {"meta": ..., "outputs": "<freeform text>"}.
        # Unwrap so parse_cluster_response sees the actual answer.
        try:
            wrapped = json.loads(raw_output)
            if isinstance(wrapped, dict) and "outputs" in wrapped:
                raw_output = wrapped["outputs"]
        except (json.JSONDecodeError, TypeError):
            pass
    except Exception as exc:
        raw_output = f"ERROR: {exc}"

    parsed = parse_cluster_response(cluster_id, raw_output)
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]

    for key in cdef.disease_keys:
        entry = parsed.get(key)
        status = "uncertain" if not parsed else ("positive" if (entry and entry["present"]) else "negative")
        evidence = (entry["evidence"] if entry else "") or "not identified"
        confidence = entry["confidence"] if entry else 0.5

        trace = Trace(
            tool="ct_vqa",
            cluster=cluster_id,
            window=cdef.window or "volume",
            slice_indices=[],
            image_refs=[ct_path],
            raw_output=raw_output,
            tool_call_id=call_id,
            prompt_hash=prompt_hash,
        )
        table.update_from_vqa(
            key,
            status=status,
            evidence=evidence,
            confidence=confidence,
            source="ct_vqa",
            trace=trace,
        )


# ── CT-Chat extra-18 draft ────────────────────────────────────────────────────────

async def _run_ctchat_draft(ct_path: str, mcp_client: Any) -> str:
    """Get CT-Chat's free-form draft to catch findings outside the 18-disease set."""
    draft_prompt = (
        "Generate a brief radiology report for this chest CT. "
        "Focus on any findings that are unusual or outside the most common pathologies. "
        "Be concise."
    )
    try:
        result = await mcp_client.call_tool(
            "report_generation_tool", {"query": draft_prompt, "image_path": ct_path}
        )
        if result is None:
            return ""
        if hasattr(result, "content") and result.content:
            text = result.content[0].text
        elif hasattr(result, "data") and isinstance(result.data, dict):
            text = result.data.get("outputs", str(result))
        else:
            text = str(result)
        try:
            wrapped = json.loads(text)
            if isinstance(wrapped, dict) and "outputs" in wrapped:
                text = wrapped["outputs"]
        except (json.JSONDecodeError, TypeError):
            pass
        return text
    except Exception:
        return ""


# ── Main orchestrator ─────────────────────────────────────────────────────────────

@dataclass(slots=True)
class VerifyFirstResult:
    report: str
    table: FindingTable
    extra_draft: str
    trace_problems: list[str]


async def run_verify_first(
    ct_path: str,
    *,
    toolbox_url: str = "http://127.0.0.1:8080/mcp",
    tmp_dir: str | Path | None = None,
) -> VerifyFirstResult:
    """Full verify-first pipeline for one CT scan.

    Args:
        ct_path: Path to the NIfTI CT volume (.nii.gz).
        toolbox_url: MCP server URL for CT-Chat tools.
        tmp_dir: Directory for temporary slice PNGs. Defaults to /tmp/vfr/<scan-stem>.

    Returns:
        VerifyFirstResult with the final report + table + trace integrity info.
    """
    from fastmcp import Client as MCPClient

    tmp_dir = Path(tmp_dir or f"/tmp/vfr/{Path(ct_path).stem}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Stage 0: load pre-computed classifier probs
    probs = load_classifier_probs(ct_path)
    table = FindingTable(classifier_probs=probs)

    vqa = SliceVQA()
    call_counter = [0]

    async with MCPClient(toolbox_url, timeout=3600) as mcp_client:
        # Stage 1: run 2D (C1-C3) and 3D (C4-C6) branches concurrently
        tasks_2d = [
            asyncio.create_task(
                _run_2d_cluster(cid, ct_path, table, vqa, tmp_dir, call_counter)
            )
            for cid in ("C1", "C2", "C3")
        ]
        tasks_3d = [
            asyncio.create_task(
                _run_3d_cluster(cid, ct_path, table, mcp_client, call_counter)
            )
            for cid in ("C4", "C5", "C6")
        ]
        task_draft = asyncio.create_task(_run_ctchat_draft(ct_path, mcp_client))

        await asyncio.gather(*tasks_2d, *tasks_3d, task_draft, return_exceptions=True)
        extra_draft = task_draft.result() if not task_draft.exception() else ""

    # Stage 2: critic
    rule_critic(table)
    resolve_conflicts(table)

    if has_flags(table):
        keys_to_reverify = await global_review(table)
        # Note: re-verification would be a +1-2 call round;
        # for now we mark them as uncertain (handled by resolve_conflicts already).
        # Full re-verify loop is a future extension (v1stRad §7c).

    # Stage 3: report
    from app.runtime.report_writer import write_report
    report = await write_report(table, extra_draft)

    trace_problems = table.check_trace_completeness()
    return VerifyFirstResult(
        report=report,
        table=table,
        extra_draft=extra_draft,
        trace_problems=trace_problems,
    )
