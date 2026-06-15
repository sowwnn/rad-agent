"""18-Finding Table — central data structure of the verify-first pipeline.

Each of the 18 CT-RATE pathologies gets one ``Finding`` record. Every record
MUST carry a complete ``trace`` back to the specific tool call, model, slices and
raw VLM output that produced it (v1stRad §6, R9).

Key design decisions:
- Negative findings still get a trace. "Tool X said absent on slices [...]" is
  auditable; silent absence is not.
- ``raw_output`` stores the VLM's verbatim reply — not the parsed conclusion — so
  downstream audit can check whether `status=positive` is actually supported.
- ``conflict_flag`` is set by the rule-critic (§7a); ``status="uncertain"`` is the
  conflict-resolution output (§7b).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from app.runtime.routing import ROUTES, ROUTE_BY_KEY, DiseaseRoute


# ── Trace (§6 bắt buộc) ────────────────────────────────────────────────────────────

@dataclass
class Trace:
    tool: str                   # "slice_vqa" | "ct_vqa" | "none"
    cluster: str                # "C1".."C6"
    window: str                 # CT window applied
    slice_indices: list[int]    # exact axial indices shown (empty for 3D volumes)
    image_refs: list[str]       # file paths that were passed to the tool
    raw_output: str             # verbatim VLM reply (not the parsed JSON)
    model: str = ""             # model id + version
    tool_call_id: str = ""      # generated id: "{cluster}_{tool}_{idx}"
    segmentation_ref: str = ""  # path to TotalSeg mask used (if any)
    prompt_hash: str = ""       # sha256 of the prompt sent (for reproducibility)

    def set_prompt(self, prompt: str) -> None:
        self.prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]


def _empty_trace(route: DiseaseRoute) -> Trace:
    return Trace(
        tool="none",
        cluster=route.cluster,
        window=route.window,
        slice_indices=[],
        image_refs=[],
        raw_output="",
    )


# ── Finding (one per disease) ───────────────────────────────────────────────────────

@dataclass
class Finding:
    disease_key: str
    canonical_label: str
    status: str = "unverified"     # "positive" | "negative" | "uncertain" | "unverified"
    source: str = "unverified"     # "slice_vqa" | "ct_vqa" | "classifier_only"
    evidence: str = ""             # short human-readable evidence string
    confidence: float = 0.0
    classifier_prob: float = 0.0   # pre-computed CT-CLIP probability
    conflict_flag: bool = False    # set by rule-critic (§7a)
    trace: Trace = field(default_factory=lambda: Trace("none", "", "", [], [], ""))

    def as_dict(self) -> dict[str, Any]:
        clf = round(self.classifier_prob, 3)
        if clf < 0.10:
            clf_tier = "very_low"
        elif clf < 0.30:
            clf_tier = "low"
        elif clf < 0.55:
            clf_tier = "borderline"
        elif clf < 0.70:
            clf_tier = "moderate"
        else:
            clf_tier = "high"

        return {
            "disease_key": self.disease_key,
            "canonical_label": self.canonical_label,
            "status": self.status,
            "source": self.source,
            "evidence": self.evidence,
            "confidence": round(self.confidence, 2),
            "clf_prior": {"prob": clf, "tier": clf_tier},
            "conflict": self.conflict_flag,
            "trace": {
                "tool_call_id": self.trace.tool_call_id,
                "tool": self.trace.tool,
                "cluster": self.trace.cluster,
                "window": self.trace.window,
                "slice_indices": self.trace.slice_indices,
                "prompt_hash": self.trace.prompt_hash,
            },
        }


# ── Table ───────────────────────────────────────────────────────────────────────────

class FindingTable:
    """Ordered container of 18 findings, one per route."""

    def __init__(self, classifier_probs: dict[str, float] | None = None) -> None:
        self._findings: dict[str, Finding] = {}
        for route in ROUTES:
            prob = (classifier_probs or {}).get(route.canonical_label, 0.0)
            f = Finding(
                disease_key=route.disease_key,
                canonical_label=route.canonical_label,
                classifier_prob=prob,
                trace=_empty_trace(route),
            )
            self._findings[route.disease_key] = f

    # -- read ----------------------------------------------------------------------

    def __getitem__(self, disease_key: str) -> Finding:
        return self._findings[disease_key]

    def all(self) -> list[Finding]:
        return list(self._findings.values())

    def positives(self) -> list[Finding]:
        return [f for f in self._findings.values() if f.status == "positive"]

    def flagged(self) -> list[Finding]:
        return [f for f in self._findings.values() if f.conflict_flag]

    # -- write ---------------------------------------------------------------------

    def update_from_vqa(
        self,
        disease_key: str,
        *,
        status: str,
        evidence: str,
        confidence: float,
        source: str,
        trace: Trace,
    ) -> None:
        """Record a verified finding from a VQA call."""
        f = self._findings[disease_key]
        f.status = status
        f.evidence = evidence
        f.confidence = confidence
        f.source = source
        f.trace = trace

    # -- serialise -----------------------------------------------------------------

    def to_json(self, indent: int = 2) -> str:
        return json.dumps([f.as_dict() for f in self.all()], indent=indent, ensure_ascii=False)

    def as_text_summary(self) -> str:
        """Compact text block fed to the report-writer prompt."""
        lines: list[str] = []
        for f in self.all():
            flag = " [CONFLICT]" if f.conflict_flag else ""
            clf = f.classifier_prob
            if clf < 0.10:
                clf_hint = "very_low"
            elif clf < 0.30:
                clf_hint = "low"
            elif clf < 0.55:
                clf_hint = "borderline"
            elif clf < 0.70:
                clf_hint = "moderate"
            else:
                clf_hint = "high"
            lines.append(
                f"- {f.canonical_label}: {f.status}{flag}"
                + (f" | evidence: {f.evidence}" if f.evidence else "")
                + f" | clf={clf:.2f}({clf_hint})"
                + (f" | vqa_conf={f.confidence:.2f}" if f.confidence else "")
            )
        return "\n".join(lines)

    # -- trace integrity check (for CI / R9) ---------------------------------------

    def check_trace_completeness(self) -> list[str]:
        """Return list of problems. Empty list = table is traceable."""
        problems: list[str] = []
        for f in self.all():
            if f.status == "unverified":
                problems.append(f"{f.disease_key}: still unverified")
                continue
            if not f.trace.tool_call_id:
                problems.append(f"{f.disease_key}: missing trace.tool_call_id")
            if not f.trace.raw_output:
                problems.append(f"{f.disease_key}: missing trace.raw_output")
            if f.trace.tool == "slice_vqa" and not f.trace.slice_indices:
                problems.append(f"{f.disease_key}: slice_vqa trace missing slice_indices")
            if not f.trace.image_refs and f.trace.tool != "none":
                problems.append(f"{f.disease_key}: missing trace.image_refs")
        return problems
