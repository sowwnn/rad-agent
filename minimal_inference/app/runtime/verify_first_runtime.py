"""Verify-first orchestrator (v1stRad §12).

Replaces agent_runtime.py's dynamic-routing LLM loop with a deterministic
6-cluster pipeline:

    PRE-COMPUTE (offline)
        masks  = TotalSegmentator (pre-computed, not called here)
        probs  = CT-CLIP classifier (pre-computed, loaded from cache)

    VERIFY (2D branch: slice_vqa C1-C3 concurrent; 3D branch: CT-Chat C4-C6 concurrent)
        table  = 18-finding table, one record per disease

    CRITIC
        rule_critic(table)          # 0 API calls
        resolve_conflicts(table)    # 0 API calls
        global_review(table)?       # 0-1 Gemini call if flags exist

    REPORT
        gemini_report(table, extra) # 1 Gemini call

2D branch backend is selected via SLICE_VQA_BACKEND env var:
    SLICE_VQA_BACKEND=claude   (default) → Anthropic Claude API (CLAUDE_API_KEY)
    SLICE_VQA_BACKEND=gemini             → Google Gemini API (GENAI_API_KEY or GEMINI_API_KEY)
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
    cross_cluster_consistency,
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


# ── 2D branch: slice_vqa (Claude or Gemini) ───────────────────────────────────────

_SLICE_VQA_SYSTEM = (
    "You are an expert chest CT radiologist. "
    "Examine the provided axial slice images carefully and respond ONLY with "
    "the JSON object specified in the prompt — no markdown, no code fences, "
    "no text outside the JSON.\n\n"
    "CALIBRATION RULES — follow strictly:\n"
    "1. Mark present=true ONLY when you see CLEAR, UNAMBIGUOUS radiological evidence "
    "in the provided images. If the finding is subtle, borderline, or uncertain, mark present=false.\n"
    "2. A CT-CLIP classifier has pre-screened the FULL volume. Each finding has a PRIOR PROBABILITY "
    "shown in the prompt. When a finding has a LOW prior (< 0.15), you need VERY STRONG "
    "visual evidence to override it — a subtle or ambiguous sign is NOT enough.\n"
    "3. When a finding has a HIGH prior (> 0.65) but you do not see it clearly, mark it "
    "present=false but use a lower confidence (0.65-0.75) to flag the disagreement.\n"
    "4. CONFIDENCE reflects certainty of your decision (present OR absent):\n"
    "   0.95 = unmistakably clear | 0.80 = confident | 0.65 = ambiguous | 0.50 = 50/50 toss-up\n"
    "   Normal / clearly absent findings should score ≥ 0.80, NOT 0.50.\n"
    "5. Keep each evidence string under 25 words. Do not elaborate."
)


class ClaudeSliceVQA:
    """Claude API backend for the verify-first 2D branch (C1-C3 clusters)."""

    backend_name = "Claude"

    def __init__(self) -> None:
        import base64 as _base64
        import anthropic
        api_key = os.environ.get("CLAUDE_API_KEY")
        if not api_key:
            raise RuntimeError("CLAUDE_API_KEY not set for SliceVQA (Claude backend)")
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = os.environ.get("SLICE_VQA_CLAUDE_MODEL",
                                     os.environ.get("SLICE_VQA_MODEL", "claude-sonnet-4-6"))
        self._b64 = _base64

    def run(self, png_paths: list[str], prompt: str) -> str:
        content: list[dict] = []
        for path in png_paths:
            with open(path, "rb") as f:
                b64 = self._b64.b64encode(f.read()).decode()
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": b64},
            })
        content.append({"type": "text", "text": prompt})
        response = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            temperature=0.0,
            system=_SLICE_VQA_SYSTEM,
            messages=[{"role": "user", "content": content}],
        )
        return "".join(
            getattr(block, "text", "") for block in response.content
            if getattr(block, "type", None) == "text"
        )


class GeminiSliceVQA:
    """Gemini API backend for the verify-first 2D branch (C1-C3 clusters)."""

    backend_name = "Gemini"

    def __init__(self) -> None:
        import base64 as _base64
        from google import genai
        from google.genai import types as _gtypes
        api_key = os.environ.get("GENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GENAI_API_KEY or GEMINI_API_KEY not set for SliceVQA (Gemini backend)"
            )
        self._client = genai.Client(api_key=api_key)
        self._model = os.environ.get("SLICE_VQA_GEMINI_MODEL", "gemini-2.5-flash")
        self._gtypes = _gtypes
        self._b64 = _base64

    def run(self, png_paths: list[str], prompt: str) -> str:
        inputs = []
        for path in png_paths:
            with open(path, "rb") as f:
                image_bytes = f.read()
            inputs.append(
                self._gtypes.Part.from_bytes(data=image_bytes, mime_type="image/png")
            )
        inputs.append(_SLICE_VQA_SYSTEM + "\n\n" + prompt)
        response = self._client.models.generate_content(
            model=self._model,
            contents=inputs,
            config=self._gtypes.GenerateContentConfig(temperature=0.0),
        )
        return response.text


# SliceVQA is a type alias kept for backwards-compat with _run_2d_cluster / _collect_2d_raw
SliceVQA = ClaudeSliceVQA


def make_slice_vqa() -> ClaudeSliceVQA | GeminiSliceVQA:
    """Instantiate the slice_vqa backend selected by SLICE_VQA_BACKEND (default: claude)."""
    backend = os.environ.get("SLICE_VQA_BACKEND", "claude").lower()
    if backend == "gemini":
        return GeminiSliceVQA()
    return ClaudeSliceVQA()


def _build_prompt_with_prior(cluster_id: str, clf_probs: dict[str, float]) -> str:
    """Append classifier prior block to the cluster prompt."""
    from app.runtime.clusters import get_prompt, CLUSTER_DEFS
    base = get_prompt(cluster_id)
    keys = CLUSTER_DEFS[cluster_id].disease_keys
    prior_lines = ["", "CLASSIFIER PRIOR (CT-CLIP pre-computed, use as calibration):"]
    for k in keys:
        p = clf_probs.get(k, 0.0)
        if p < 0.10:
            hint = "very unlikely"
        elif p < 0.30:
            hint = "unlikely"
        elif p < 0.55:
            hint = "borderline"
        elif p < 0.70:
            hint = "moderate"
        else:
            hint = "likely"
        prior_lines.append(f"  {k}: {p:.2f} ({hint})")
    return base + "\n".join(prior_lines)


# ── Call 2: Skeptical critic (text-only, no images) ───────────────────────────────

_CRITIC_SYSTEM = """\
You are a skeptical radiology QA critic. A first-pass VQA reader has examined axial CT \
slices and reported preliminary findings. Your job is to CHALLENGE these findings and \
decide the final verdict.

YOUR BIAS IS DELIBERATELY TOWARD NEGATIVE. This is intentional — the VQA reader \
over-diagnoses from limited slices. You must apply the following rules strictly:

RULE 1 — CLASSIFIER VETO (hard rule, no exceptions):
  If a finding is marked present=true but clf_prior < 0.10, ALWAYS flip to present=false.
  CT-CLIP has reviewed the full volume; a score near zero means the finding is essentially \
absent. A few ambiguous slices cannot override this.

RULE 2 — CLASSIFIER SKEPTICISM (soft rule):
  If clf_prior < 0.30 and the VQA evidence is vague ("possible", "may represent", \
"cannot exclude", "consistent with"), flip to present=false.

RULE 3 — ALTERNATIVE EXPLANATION (differential diagnosis):
  For each VQA positive finding, consider: could the described visual feature be a \
normal variant or artifact?
  - "Hyperlucency" → could be patient positioning, beam hardening, or normal aeration
  - "Hypodense fluid" → could be atelectatic lung, cardiac structure, or dependent fat
  - "Opacity" → could be respiratory motion, partial volume, or normal vessel cross-section
  - "Thickening" → could be normal bronchial wall at this window/slice
  If an alternative explanation is plausible and clf_prior < 0.50, flip to present=false.

RULE 4 — CROSS-CLUSTER CONSISTENCY:
  You receive findings already confirmed by OTHER clusters. If a VQA positive finding \
contradicts a high-confidence result from another cluster, flag it and lean negative.

RULE 5 — SEVERITY CALIBRATION:
  VQA readers tend to describe findings as more severe than they are ("large", "extensive", \
"significant"). Downgrade severity language but do not flip status based on severity alone.

OUTPUT — return ONLY this JSON (no markdown):
{
  "verdicts": {
    "<disease_key>": {
      "present": true/false,
      "evidence": "<specific radiological description, ≤20 words, or 'not identified'>",
      "confidence": 0.0-1.0,
      "critic_note": "<one sentence: why you kept or flipped the VQA decision>"
    }
  }
}
"""


def _build_critic_prompt(
    cluster_id: str,
    vqa_parsed: dict,
    clf_probs: dict[str, float],
    known_findings: dict[str, str],
) -> str:
    """Build the text-only critic prompt for call 2.

    known_findings: {disease_key: status} from clusters already completed.
    """
    lines = [f"Cluster: {cluster_id}\n"]

    lines.append("## VQA Reader Preliminary Findings:")
    for key, entry in vqa_parsed.items():
        p = clf_probs.get(key, 0.0)
        tier = ("very_unlikely" if p < 0.10 else "unlikely" if p < 0.30
                else "borderline" if p < 0.55 else "moderate" if p < 0.70 else "likely")
        present_str = "PRESENT" if entry.get("present") else "absent"
        lines.append(
            f"  {key}: {present_str} | conf={entry.get('confidence', 0):.2f} "
            f"| clf_prior={p:.3f} ({tier})\n"
            f"    evidence: \"{entry.get('evidence', '')}\""
        )

    if known_findings:
        lines.append("\n## Already-confirmed findings from other clusters (do NOT contradict unless there is strong reason):")
        for k, status in known_findings.items():
            lines.append(f"  {k}: {status}")

    lines.append(
        "\n## Your task:\n"
        "Apply the 5 rules above. For each finding, decide the final present/absent verdict.\n"
        "Be specific in evidence. Be ruthless about flipping false positives.\n"
        "Return ONLY the JSON."
    )
    return "\n".join(lines)


async def _run_critic_call(
    cluster_id: str,
    vqa_parsed: dict,
    clf_probs: dict[str, float],
    known_findings: dict[str, str],
) -> dict:
    """Call Gemini (text-only) to critique and finalize VQA findings.

    Returns same structure as parse_cluster_response: {key: {present, evidence, confidence}}.
    Falls back to vqa_parsed with hard-veto applied if Gemini is unavailable.
    """
    api_key = os.environ.get("GENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return _apply_hard_veto_fallback(vqa_parsed, clf_probs)

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return _apply_hard_veto_fallback(vqa_parsed, clf_probs)

    prompt = _build_critic_prompt(cluster_id, vqa_parsed, clf_probs, known_findings)

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=[
                types.Part.from_text(text=_CRITIC_SYSTEM),
                types.Part.from_text(text=prompt),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
                max_output_tokens=1024,
            ),
        )
        if not response.text:
            raise ValueError("empty response")
        data = json.loads(response.text)
        verdicts = data.get("verdicts", {})
        result = {}
        for key, v in verdicts.items():
            if key not in vqa_parsed:
                continue
            result[key] = {
                "present": bool(v.get("present", False)),
                "evidence": str(v.get("evidence", "not identified")).strip(),
                "confidence": float(v.get("confidence", 0.5)),
                "critic_note": str(v.get("critic_note", "")),
            }
        # Fill any missing keys with hard-veto fallback
        for key in vqa_parsed:
            if key not in result:
                result[key] = _apply_hard_veto_fallback(
                    {key: vqa_parsed[key]}, clf_probs
                )[key]
        return result
    except Exception:
        return _apply_hard_veto_fallback(vqa_parsed, clf_probs)


def _apply_hard_veto_fallback(
    vqa_parsed: dict, clf_probs: dict[str, float]
) -> dict:
    """Apply hard veto locally when critic call is unavailable."""
    from app.runtime.rule_critic import CLF_HARD_VETO
    result = {}
    for key, entry in vqa_parsed.items():
        e = dict(entry)
        clf = clf_probs.get(key, 0.0)
        if e.get("present") and clf < CLF_HARD_VETO:
            e["present"] = False
            e["evidence"] = f"not identified (classifier veto: clf={clf:.3f})"
            e["confidence"] = 0.70
        result[key] = e
    return result


async def _run_2d_cluster(
    cluster_id: str,
    ct_path: str,
    table: FindingTable,
    vqa: SliceVQA,
    tmp_dir: Path,
    call_counter: list[int],
    known_findings: dict[str, str] | None = None,
) -> None:
    """Run one 2D cluster: slice_vqa (call 1) → critic (call 2) → update table.

    known_findings: {disease_key: status} from clusters completed before this one,
    passed to the critic so it can catch cross-cluster contradictions.
    """
    cdef = CLUSTER_DEFS[cluster_id]
    clf_probs = {k: table[k].classifier_prob for k in cdef.disease_keys}

    # ── Call 1: slice VQA (image-based observations) ─────────────────────────────
    prompt = _build_prompt_with_prior(cluster_id, clf_probs)
    z_indices = select_slices(ct_path, cdef)
    png_paths = extract_windowed_pngs(ct_path, z_indices, cdef.window, tmp_dir / cluster_id)

    call_counter[0] += 1
    call_id = f"{cluster_id}_slice_vqa_{call_counter[0]:04d}"

    raw_output = await asyncio.get_event_loop().run_in_executor(
        None, vqa.run, png_paths, prompt
    )
    vqa_parsed = parse_cluster_response(cluster_id, raw_output)

    # ── Call 2: skeptical critic (text-only synthesis) ────────────────────────────
    call_counter[0] += 1
    critic_id = f"{cluster_id}_critic_{call_counter[0]:04d}"

    final_parsed = await _run_critic_call(
        cluster_id, vqa_parsed, clf_probs, known_findings or {}
    )

    # ── Write to table ─────────────────────────────────────────────────────────────
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    for key in cdef.disease_keys:
        entry = final_parsed.get(key) or vqa_parsed.get(key)
        status = "negative"
        evidence = "not identified"
        confidence = 0.5
        if entry:
            status = "positive" if entry["present"] else "negative"
            evidence = entry["evidence"] or ("present" if entry["present"] else "not identified")
            confidence = entry["confidence"]

        critic_note = (final_parsed.get(key) or {}).get("critic_note", "")
        combined_raw = json.dumps({
            "vqa_raw": raw_output,
            "vqa_parsed": vqa_parsed.get(key),
            "critic_final": entry,
        }, ensure_ascii=False)

        trace = Trace(
            tool="slice_vqa",
            cluster=cluster_id,
            window=cdef.window,
            slice_indices=z_indices,
            image_refs=png_paths,
            raw_output=combined_raw,
            model=vqa._model,
            tool_call_id=f"{call_id}+{critic_id}",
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
            raw_output = result.content[0].text or ""
        elif result is not None and hasattr(result, "data") and isinstance(result.data, dict):
            raw_output = result.data.get("outputs", str(result)) or ""
        else:
            raw_output = str(result) if result is not None else ""
        # CT-Chat wraps its answer in {"meta": ..., "outputs": "<freeform text>"}.
        # Unwrap so parse_cluster_response sees the actual answer.
        try:
            wrapped = json.loads(raw_output)
            if isinstance(wrapped, dict) and "outputs" in wrapped:
                raw_output = wrapped["outputs"] or ""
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


# ── Raw (non-table-writing) helpers for dual-mode 3D clusters ────────────────────

async def _collect_3d_raw(
    cluster_id: str,
    ct_path: str,
    mcp_client: Any,
    call_counter: list[int],
) -> dict:
    """Run CT-Chat for one cluster and return raw results without touching the table."""
    prompt = get_prompt(cluster_id)
    call_counter[0] += 1
    call_id = f"{cluster_id}_ct_vqa_{call_counter[0]:04d}"
    try:
        result = await mcp_client.call_tool("ct_vqa_tool", {"query": prompt, "image_path": ct_path})
        if result is not None and hasattr(result, "content") and result.content:
            raw_output = result.content[0].text or ""
        elif result is not None and hasattr(result, "data") and isinstance(result.data, dict):
            raw_output = result.data.get("outputs", str(result)) or ""
        else:
            raw_output = str(result) if result is not None else ""
        try:
            wrapped = json.loads(raw_output)
            if isinstance(wrapped, dict) and "outputs" in wrapped:
                raw_output = wrapped["outputs"] or ""
        except (json.JSONDecodeError, TypeError):
            pass
    except Exception as exc:
        raw_output = f"ERROR: {exc}"
    return {
        "parsed": parse_cluster_response(cluster_id, raw_output),
        "raw_output": raw_output,
        "call_id": call_id,
        "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest()[:16],
    }


async def _collect_2d_raw(
    cluster_id: str,   # companion cluster, e.g. "C4_2D"
    ct_path: str,
    vqa: SliceVQA,
    tmp_dir: Path,
    call_counter: list[int],
) -> dict:
    """Run slice_vqa on the 2D companion cluster and return raw results."""
    cdef = CLUSTER_DEFS[cluster_id]
    prompt = get_prompt(cluster_id)
    z_indices = select_slices(ct_path, cdef)
    png_paths = extract_windowed_pngs(ct_path, z_indices, cdef.window, tmp_dir / cluster_id)
    call_counter[0] += 1
    call_id = f"{cluster_id}_slice_vqa_{call_counter[0]:04d}"
    raw_output = await asyncio.get_event_loop().run_in_executor(None, vqa.run, png_paths, prompt)
    return {
        "parsed": parse_cluster_response(cluster_id, raw_output),
        "raw_output": raw_output,
        "call_id": call_id,
        "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest()[:16],
        "z_indices": z_indices,
        "png_paths": png_paths,
        "model": vqa._model,
    }


_ARBITRATION_SYSTEM = (
    "You are a senior chest CT radiologist acting as a final arbitrator. "
    "You receive findings from three independent sources and must decide the final status "
    "for each finding. Be conservative — only call positive when the evidence is convincing."
)


def _is_ctchat_failure(raw_output: str, parsed: dict | None = None) -> bool:
    """Return True if CT-Chat gave no usable answer.

    Catches the three observed failure modes: empty/error output, system-prompt
    leakage (the model echoing its own instructions instead of answering), and
    output that yielded no parseable finding. Without the leak/parse checks a
    leaked prompt slips through and is silently treated as a real "absent",
    producing fake "both agree: absent" arbitration logs.
    """
    s = raw_output.strip()
    if not s or s == "." or s.startswith("ERROR:") or len(s) < 5:
        return True
    if "You are CT-CHAT" in s:  # system-prompt leakage
        return True
    if parsed is not None and not parsed:  # nothing parseable extracted
        return True
    return False


# Confidence at/above which a 2D-agent finding is trusted on its own when CT-Chat is
# unavailable or disagrees — BUT classifier hard-veto still applies above this.
_VQA_TRUST_CONF = 0.7


def _rule_based_arbitration(
    cluster_id: str,
    raw_3d: dict,
    raw_2d: dict,
    clf_probs: dict[str, float],
    vqa_label: str = "slice_vqa 2D",
) -> dict[str, dict]:
    """Pure-Python fallback arbitration using the same decision rules as the Gemini call.

    Used when the Gemini arbitration call fails for any reason.
    """
    cdef = CLUSTER_DEFS[cluster_id]
    result: dict[str, dict] = {}
    ct_failed = _is_ctchat_failure(raw_3d.get("raw_output", ""), raw_3d.get("parsed"))

    from app.runtime.rule_critic import CLF_HARD_VETO, CONFLICT_LOW
    for key in cdef.disease_keys:
        e3 = raw_3d["parsed"].get(key, {})
        e2 = raw_2d["parsed"].get(key, {})
        ct3_pos = bool(e3.get("present"))
        vqa2_pos = bool(e2.get("present"))
        vqa_conf = float(e2.get("confidence", 0.5))
        clf = clf_probs.get(key, 0.0)

        # Hard veto applies in arbitration too: classifier near-zero wins over all agents.
        any_positive = ct3_pos or vqa2_pos
        if any_positive and clf < CLF_HARD_VETO:
            result[key] = {
                "status": "negative",
                "reasoning": f"Classifier hard veto (clf={clf:.3f}): overriding agent positive.",
            }
            continue

        if ct_failed:
            if vqa2_pos and vqa_conf >= _VQA_TRUST_CONF and clf >= CONFLICT_LOW:
                status, reason = "positive", (
                    f"CT-Chat unavailable; {vqa_label} positive (conf {vqa_conf:.2f}): trust agent."
                )
            elif vqa2_pos and clf < CONFLICT_LOW:
                status, reason = "uncertain", (
                    f"CT-Chat unavailable; {vqa_label} positive but classifier low ({clf:.2f}): uncertain."
                )
            elif vqa2_pos:
                status, reason = "uncertain", (
                    f"CT-Chat unavailable; {vqa_label} positive but low conf ({vqa_conf:.2f}): uncertain."
                )
            elif clf >= 0.50:
                status, reason = "uncertain", (
                    f"CT-Chat unavailable; {vqa_label} negative but classifier moderate ({clf:.2f}): uncertain."
                )
            else:
                status, reason = "negative", (
                    f"CT-Chat unavailable; {vqa_label} negative, classifier low ({clf:.2f}): negative."
                )
        elif ct3_pos and vqa2_pos:
            status, reason = "positive", f"Both CT-Chat and {vqa_label} agree: present."
        elif not ct3_pos and not vqa2_pos:
            status, reason = "negative", f"Both CT-Chat and {vqa_label} agree: absent."
        elif ct3_pos and not vqa2_pos:
            # CT-Chat alone claims present; the trusted 2D agent says absent. CT-Chat
            # alone is weak, so lean on the 2D agent unless the classifier backs CT-Chat.
            if clf >= 0.50:
                status, reason = "uncertain", (
                    f"CT-Chat positive, {vqa_label} negative, classifier moderate ({clf:.2f}): uncertain."
                )
            else:
                status, reason = "negative", (
                    f"CT-Chat positive but {vqa_label} negative and classifier low ({clf:.2f}): negative."
                )
        else:  # vqa2_pos and not ct3_pos
            # Trust the 2D agent's confidence; the classifier is a soft prior, not a veto.
            if vqa_conf >= _VQA_TRUST_CONF:
                status, reason = "positive", (
                    f"{vqa_label} positive (conf {vqa_conf:.2f}), CT-Chat negative: trust agent."
                )
            else:
                status, reason = "uncertain", (
                    f"{vqa_label} positive (conf {vqa_conf:.2f}), CT-Chat negative: uncertain."
                )

        result[key] = {"status": status, "reasoning": reason}
    return result


async def _arbitrate_3d_cluster(
    cluster_id: str,
    raw_3d: dict,
    raw_2d: dict,
    clf_probs: dict[str, float],
    vqa_label: str = "slice_vqa 2D",
) -> tuple[dict[str, dict], str]:
    """Call Gemini to arbitrate CT-Chat 3D vs slice_vqa 2D vs classifier.

    Returns (arbitration_dict, source) where source is "gemini" or "rules".
    arbitration_dict: {disease_key: {"status": str, "reasoning": str}}
    Always succeeds — falls back to rule-based arbitration if Gemini fails.
    """
    cdef = CLUSTER_DEFS[cluster_id]

    ct_failed = _is_ctchat_failure(raw_3d.get("raw_output", ""), raw_3d.get("parsed"))

    def _fmt(parsed: dict, label: str, failed: bool = False) -> str:
        if failed:
            return f"{label}:\n  [FAILED — no usable output]"
        lines = [f"{label}:"]
        for key in cdef.disease_keys:
            e = parsed.get(key, {})
            lines.append(
                f'  {key}: present={e.get("present","?")}, '
                f'evidence="{e.get("evidence","n/a")}", '
                f'confidence={e.get("confidence","?")}'
            )
        return "\n".join(lines)

    clf_block = "Classifier (CT-CLIP pre-computed probability):\n" + "\n".join(
        f"  {k}: {clf_probs.get(k, 0.0):.3f}" for k in cdef.disease_keys
    )

    # Build a valid JSON template string (no pipe chars) to avoid confusing JSON mode
    keys_json = ",\n".join(
        f'  "{k}": {{"status": "FILL_positive_negative_or_uncertain", "reasoning": "FILL_one_sentence"}}'
        for k in cdef.disease_keys
    )
    prompt = (
        f"Cluster: {cluster_id}\n\n"
        + _fmt(raw_3d["parsed"], "CT-Chat 3D (full volume analysis)", failed=ct_failed)
        + "\n\n"
        + _fmt(raw_2d["parsed"], f"{vqa_label} (axial slices)")
        + "\n\n"
        + clf_block
        + "\n\n"
        "DECISION RULES:\n"
        "1. Both 2D and 3D agree → use their consensus.\n"
        f"2. The {vqa_label} agent is the trusted radiology reader. When it reports a "
        "finding present with confidence ≥ 0.70, mark positive — even if CT-Chat is "
        "unavailable/negative and the classifier probability is low. The classifier is a "
        "weak statistical prior, NOT evidence; never let a low classifier score override a "
        "confident agent finding.\n"
        f"3. {vqa_label} positive but confidence < 0.70, CT-Chat negative → uncertain.\n"
        f"4. Only CT-Chat positive, {vqa_label} negative → negative unless the classifier is "
        "≥ 0.50 (then uncertain); CT-Chat alone is weak.\n"
        "5. If CT-Chat output is marked [FAILED], ignore it entirely and decide from the "
        f"{vqa_label} agent + classifier prior only.\n"
        "6. CT-Chat evidence that verbatim copies the question terms is WEAK; discount it.\n\n"
        "Replace all FILL_* placeholders. Return ONLY valid JSON:\n"
        "{\n" + keys_json + "\n}"
    )

    api_key = os.environ.get("GENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    gemini_error = ""
    if api_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=os.environ.get("GEMINI_MODEL", "gemini-2.5-pro"),
                contents=[
                    types.Part.from_text(text=_ARBITRATION_SYSTEM),
                    types.Part.from_text(text=prompt),
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                    max_output_tokens=512,
                ),
            )
            if response.text is None:
                raise ValueError("Gemini returned empty response")
            data = json.loads(response.text)
            filtered = {k: v for k, v in data.items() if k in cdef.disease_keys}
            if len(filtered) == len(cdef.disease_keys):
                return filtered, "gemini"
            gemini_error = f"incomplete response: only {list(filtered.keys())}"
        except Exception as exc:
            gemini_error = str(exc)
    else:
        gemini_error = "no API key"

    # Fall back to deterministic rule-based arbitration
    fallback = _rule_based_arbitration(cluster_id, raw_3d, raw_2d, clf_probs, vqa_label=vqa_label)
    short_error = gemini_error.split("\n")[0][:80]
    for v in fallback.values():
        v["reasoning"] += f" [rule-fallback: {short_error}]"
    return fallback, f"rules({short_error})"


_TARGETED_REQUERY_PROMPTS: dict[str, str] = {
    "lymphadenopathy": (
        "FOCUSED QUESTION: Does this chest CT show mediastinal or hilar lymphadenopathy?\n"
        "Specifically examine:\n"
        "- Right paratracheal (2R, 4R): alongside the trachea on the right\n"
        "- Left paratracheal (2L, 4L): alongside the trachea on the left\n"
        "- Subcarinal (station 7): inferior to the carina\n"
        "- Hilar (10R, 10L): adjacent to the mainstem bronchi\n"
        "- Aortopulmonary window (station 5)\n"
        "A lymph node is enlarged when its SHORT-AXIS diameter is clearly > 1 cm.\n"
        "Answer YES or NO, then describe the largest node you see and its location.\n"
        "Format: YES/NO | station: <station> | short-axis: <mm> mm | evidence: <description>"
    ),
    "hiatal_hernia": (
        "FOCUSED QUESTION: Does this chest CT show a hiatal hernia?\n"
        "Look carefully at the posterior mediastinum, especially the region behind the heart\n"
        "and at/above the level of the diaphragmatic crura (esophageal hiatus).\n"
        "- Sliding hiatal hernia: cardia/gastric fundus above the diaphragm\n"
        "- Paraesophageal hernia: stomach or bowel alongside the esophagus in the chest\n"
        "- Even a small amount of stomach above the diaphragm counts\n"
        "Answer YES or NO, then describe what you see.\n"
        "Format: YES/NO | type: <sliding/paraesophageal/mixed> | evidence: <description>"
    ),
    "mosaic_attenuation_pattern": (
        "FOCUSED QUESTION: Does this chest CT show mosaic attenuation pattern?\n"
        "Look for geographic regions of alternating high and low lung attenuation with\n"
        "distinct borders — the classic 'geographic' or 'patchwork' appearance.\n"
        "- NOT the same as patchy ground-glass opacity\n"
        "- The borders between high- and low-attenuation regions should be SHARP\n"
        "- Air trapping on expiratory images worsens the pattern, but inspiratory CT alone can show it\n"
        "Answer YES or NO, then describe the distribution.\n"
        "Format: YES/NO | distribution: <bilateral/focal/lobar> | evidence: <description>"
    ),
}


async def _targeted_ctchat_requery(
    disease_key: str,
    ct_path: str,
    mcp_client: Any,
    call_counter: list[int],
) -> bool | None:
    """Run a targeted CT-Chat query for one finding. Returns True=found, False=absent, None=error."""
    targeted_prompt = _TARGETED_REQUERY_PROMPTS.get(disease_key)
    if not targeted_prompt:
        return None

    call_counter[0] += 1
    try:
        result = await mcp_client.call_tool(
            "ct_vqa_tool", {"query": targeted_prompt, "image_path": ct_path}
        )
        if result is not None and hasattr(result, "content") and result.content:
            raw = result.content[0].text or ""
        elif result is not None and hasattr(result, "data") and isinstance(result.data, dict):
            raw = result.data.get("outputs", str(result)) or ""
        else:
            raw = str(result) if result is not None else ""
        try:
            wrapped = json.loads(raw)
            if isinstance(wrapped, dict) and "outputs" in wrapped:
                raw = wrapped["outputs"] or ""
        except (json.JSONDecodeError, TypeError):
            pass
        low = raw.strip().lower()
        if low.startswith("yes") or low.startswith("1.") and "yes" in low[:20]:
            return True
        if low.startswith("no") or low.startswith("1.") and "no " in low[:20]:
            return False
        # Fallback: look for YES/NO anywhere in first 40 chars
        head = low[:40]
        if "yes" in head:
            return True
        if "no" in head:
            return False
        return None
    except Exception:
        return None


async def _run_3d_dual_cluster(
    cluster_id: str,
    ct_path: str,
    table: FindingTable,
    vqa: ClaudeSliceVQA | GeminiSliceVQA,
    mcp_client: Any,
    tmp_dir: Path,
    call_counter: list[int],
) -> None:
    """Run CT-Chat + slice_vqa 2D in parallel, then arbitrate with Gemini, update table."""
    companion_id = f"{cluster_id}_2D"
    cdef = CLUSTER_DEFS[cluster_id]

    results = await asyncio.gather(
        _collect_3d_raw(cluster_id, ct_path, mcp_client, call_counter),
        _collect_2d_raw(companion_id, ct_path, vqa, tmp_dir, call_counter),
        return_exceptions=True,
    )
    raw_3d = results[0] if not isinstance(results[0], Exception) else {
        "parsed": {}, "raw_output": f"ERROR: {results[0]}", "call_id": f"{cluster_id}_err", "prompt_hash": "",
    }
    raw_2d = results[1] if not isinstance(results[1], Exception) else {
        "parsed": {}, "raw_output": f"ERROR: {results[1]}", "call_id": f"{companion_id}_err",
        "prompt_hash": "", "z_indices": [], "png_paths": [], "model": "",
    }

    clf_probs = {key: table[key].classifier_prob for key in cdef.disease_keys}
    vqa_label = f"{vqa.backend_name} 2D"
    arbitration, arb_source = await _arbitrate_3d_cluster(
        cluster_id, raw_3d, raw_2d, clf_probs, vqa_label=vqa_label
    )

    combined_raw = json.dumps(
        {
            "ctchat": raw_3d["raw_output"],
            "slice_vqa": raw_2d["raw_output"],
            "arbitration": arbitration,
            "arb_source": arb_source,
        },
        ensure_ascii=False,
    )

    # Threshold: if classifier says moderate-to-high probability but both agents said negative,
    # run a targeted re-query to check if we missed a rare finding.
    CLF_REQUERY_THRESHOLD = 0.40

    for key in cdef.disease_keys:
        arb = arbitration.get(key, {})
        status = arb.get("status", "uncertain")
        # Use the 2D agent's evidence text (radiological description) when available.
        # reasoning is the arbitration logic, not medical evidence — never print it.
        e2d = raw_2d["parsed"].get(key, {})
        e3d = raw_3d["parsed"].get(key, {})
        if status == "positive":
            evidence = (
                e2d.get("evidence")
                or e3d.get("evidence")
                or arb.get("reasoning", "arbitration error")
            )
        elif status == "negative":
            evidence = (
                e2d.get("evidence")
                or e3d.get("evidence")
                or "not identified"
            )
        else:  # uncertain
            evidence = (
                e2d.get("evidence")
                or e3d.get("evidence")
                or arb.get("reasoning", "uncertain")
            )

        # Classifier-triggered re-query: when clf is moderately high but all agents said negative,
        # do a targeted follow-up to catch findings the generic prompts miss (e.g. hiatal hernia,
        # lymphadenopathy). A positive re-query upgrades to uncertain — not positive — to avoid FP.
        clf = clf_probs.get(key, 0.0)
        if (
            status == "negative"
            and clf >= CLF_REQUERY_THRESHOLD
            and key in _TARGETED_REQUERY_PROMPTS
        ):
            requery_result = await _targeted_ctchat_requery(key, ct_path, mcp_client, call_counter)
            if requery_result is True:
                status = "uncertain"
                evidence = f"Re-query found evidence (clf={clf:.2f}); both agents initially negative — needs review."

        trace = Trace(
            tool="arbitrated",
            cluster=cluster_id,
            window="dual",
            slice_indices=raw_2d.get("z_indices", []),
            image_refs=raw_2d.get("png_paths", []) + [ct_path],
            raw_output=combined_raw,
            model=raw_2d.get("model", ""),
            tool_call_id=f"{cluster_id}_arb_{raw_3d['call_id']}",
            prompt_hash=raw_3d.get("prompt_hash", ""),
        )
        table.update_from_vqa(
            key,
            status=status,
            evidence=evidence,
            confidence=0.75,
            source="arbitrated",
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

    vqa = make_slice_vqa()
    call_counter = [0]

    async with MCPClient(toolbox_url, timeout=3600) as mcp_client:
        # Stage 1a: C1 first (no prior cross-cluster context), 3D + draft start concurrently.
        tasks_3d = [
            asyncio.create_task(
                _run_3d_dual_cluster(cid, ct_path, table, vqa, mcp_client, tmp_dir, call_counter)
            )
            for cid in ("C4", "C5", "C6")
        ]
        task_draft = asyncio.create_task(_run_ctchat_draft(ct_path, mcp_client))

        await _run_2d_cluster("C1", ct_path, table, vqa, tmp_dir, call_counter,
                               known_findings={})

        # Stage 1b: C2 and C3 receive C1 results as cross-cluster context for critic.
        known_after_c1 = {
            f.disease_key: f.status
            for f in table.all()
            if f.source == "slice_vqa" and f.trace.cluster == "C1"
        }
        await asyncio.gather(
            _run_2d_cluster("C2", ct_path, table, vqa, tmp_dir, call_counter,
                            known_findings=known_after_c1),
            _run_2d_cluster("C3", ct_path, table, vqa, tmp_dir, call_counter,
                            known_findings=known_after_c1),
            return_exceptions=True,
        )

        await asyncio.gather(*tasks_3d, task_draft, return_exceptions=True)
        extra_draft = task_draft.result() if not task_draft.exception() else ""

    # Stage 2: critic
    rule_critic(table)
    cross_cluster_consistency(table)
    resolve_conflicts(table)

    if has_flags(table):
        keys_to_reverify = await global_review(table)
        for key in keys_to_reverify:
            f = table[key]
            if f.status != "uncertain":
                f.status = "uncertain"
                f.conflict_flag = True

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
