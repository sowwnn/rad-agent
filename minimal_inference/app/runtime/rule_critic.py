"""Rule-critic + conflict-resolution for the verify-first pipeline (v1stRad §7).

Stage 7a — rule_critic(table, probs):  0 API calls, pure logic.
  - Flags every finding that violates a hard rule.
  - Uses pre-computed CT-CLIP probs as a free cross-check (not as a triage filter).

Stage 7b — resolve_conflicts(table):  0 API calls, deterministic.
  - Applies routing-aware resolution rules to classifier-vs-VQA conflicts.
  - Borderline conflicts that cannot be resolved deterministically → ``uncertain``.

Stage 7c — global_review(table, client):  0-1 API call, only when flags exist.
  - Single Gemini call reviewing the whole 18-finding table.
  - Returns a list of disease_keys that need re-verification.

Both rule stages are synchronous (no async needed).
global_review is async (one network call).
"""

from __future__ import annotations

import json
import os

from app.runtime.finding_table import Finding, FindingTable
from app.runtime.routing import ROUTE_BY_KEY

# Classifier probability thresholds.
# CT-CLIP is miscalibrated per-class (under-rates lung nodule, over-rates
# consolidation/cardiomegaly), so the aggressive gate it once drove hurt both
# precision and recall vs the no-veto RUN1 baseline. Reverted to RUN1 behaviour:
# treat the classifier as a soft cross-check, not a hard gate on VQA positives.
CONFLICT_LOW = 0.05   # clf < 0.05 but VQA positive → flag (RUN1 value; was raised to 0.15)
CONFLICT_HIGH = 0.70  # clf > 0.70 but VQA negative → flag (RUN1 value; was lowered to 0.65)

# Hard veto disabled: a near-zero (miscalibrated) classifier prob must not force a
# VQA positive to negative. 0.0 means the veto branch never fires.
CLF_HARD_VETO = 0.0   # was 0.08 — disabled to stop killing true positives

# All diseases use classifier as a real signal.
# The split now only determines whether clf-veto fires (2D) or uncertainty fires (3D).
_2D_BRANCH = {
    "pleural_effusion", "pericardial_effusion", "consolidation",
    "lung_opacity", "atelectasis", "emphysema", "mosaic_attenuation_pattern",
    "interlobular_septal_thickening", "arterial_wall_calcification",
    "coronary_artery_wall_calcification", "medical_material",
}
_3D_BRANCH = {
    "lung_nodule", "lymphadenopathy", "cardiomegaly", "hiatal_hernia",
    "bronchiectasis", "peribronchial_thickening", "pulmonary_fibrotic_sequela",
}


# ── Stage 7a ───────────────────────────────────────────────────────────────────────

def rule_critic(table: FindingTable) -> FindingTable:
    """Apply hard rules, set conflict_flag in-place. Returns the same table."""
    for f in table.all():
        f.conflict_flag = False  # reset before re-checking

        if f.source == "arbitrated":
            if f.status == "uncertain":
                f.conflict_flag = True
            elif f.classifier_prob < CONFLICT_LOW and f.status == "positive":
                f.conflict_flag = True
            elif f.classifier_prob > CONFLICT_HIGH and f.status == "negative":
                f.conflict_flag = True
            continue

        # Rule 1: positive but no evidence text
        if f.status == "positive" and not f.evidence.strip():
            f.conflict_flag = True
            continue

        # Rule 2: classifier prob low but VQA says positive
        if f.classifier_prob < CONFLICT_LOW and f.status == "positive":
            f.conflict_flag = True
            continue

        # Rule 3: classifier prob high but VQA says negative
        if f.classifier_prob > CONFLICT_HIGH and f.status == "negative":
            f.conflict_flag = True
            continue

        # Rule 4: tool reported but status still unverified
        if f.trace.tool != "none" and f.status == "unverified":
            f.conflict_flag = True

    return table


# ── Stage 7b ───────────────────────────────────────────────────────────────────────

def resolve_conflicts(table: FindingTable) -> FindingTable:
    """Apply deterministic resolution of flagged conflicts. Returns same table.

    Resolution priority (strongest → weakest signal):
    1. clf < CLF_HARD_VETO + VQA positive  → force negative (hard veto, both branches)
    2. clf < CONFLICT_LOW + VQA positive   → uncertain (soft veto)
    3. clf > CONFLICT_HIGH + VQA negative  → uncertain (missed finding candidate)
    4. Arbitrated uncertain                → leave for global_review
    """
    for f in table.all():
        if not f.conflict_flag:
            continue

        if f.source == "arbitrated":
            # Leave arbitrated uncertain findings for global_review (stage 7c).
            f.conflict_flag = False
            continue

        # No evidence → uncertain regardless of classifier.
        if f.status == "positive" and not f.evidence.strip():
            f.status = "uncertain"
            continue

        key = f.disease_key
        prob = f.classifier_prob
        vqa_positive = f.status == "positive"
        vqa_negative = f.status == "negative"

        # Hard veto: classifier near-zero beats any single-pass VQA read.
        if vqa_positive and prob < CLF_HARD_VETO:
            f.status = "negative"
            f.evidence = f"Classifier probability near-zero ({prob:.3f}); overriding VQA positive."
            f.conflict_flag = False
            continue

        if key in _2D_BRANCH:
            if vqa_positive and prob < CONFLICT_LOW:
                # Classifier disagrees but not at hard-veto level → uncertain.
                f.status = "uncertain"
            elif vqa_negative and prob > CONFLICT_HIGH:
                # Classifier says present but VQA missed it → uncertain.
                f.status = "uncertain"
            else:
                f.conflict_flag = False

        elif key in _3D_BRANCH:
            if vqa_positive and prob < CONFLICT_LOW:
                f.status = "uncertain"
            elif vqa_negative and prob > CONFLICT_HIGH:
                f.status = "uncertain"
            else:
                f.conflict_flag = False

        else:
            f.status = "uncertain"

    return table


def cross_cluster_consistency(table: FindingTable) -> FindingTable:
    """Flag cross-cluster contradictions where one finding implies another.

    Example: atelectasis caused by pleural effusion in C1, but C2 says no effusion.
    Rather than overriding C2, we mark the conflicting finding as uncertain so
    global_review or the report writer can handle it conservatively.
    """
    atelectasis = table["atelectasis"]
    pleural = table["pleural_effusion"]

    # If atelectasis evidence mentions pleural effusion but C2 says negative, flag it.
    if (
        atelectasis.status == "positive"
        and pleural.status == "negative"
        and "pleural effusion" in atelectasis.evidence.lower()
    ):
        pleural.status = "uncertain"
        pleural.conflict_flag = True
        pleural.evidence = (
            f"C1 atelectasis evidence implies pleural effusion; C2 said absent — needs review. "
            f"[C1 evidence: {atelectasis.evidence}]"
        )

    return table


def has_flags(table: FindingTable) -> bool:
    return any(f.conflict_flag for f in table.all())


def has_uncertain(table: FindingTable) -> bool:
    return any(f.status == "uncertain" for f in table.all())


# ── Stage 7c ───────────────────────────────────────────────────────────────────────

_REVIEW_SYSTEM = (
    "You are a radiology QA reviewer. You receive a 18-finding verification table "
    "from a chest CT pipeline. Each finding has a status (positive/negative/uncertain), "
    "evidence text, classifier probability, and a conflict_flag.\n"
    "Your job: identify findings where the evidence does NOT support the status, or "
    "where classifier vs VQA disagreement is unresolved. Return ONLY a JSON object:\n"
    '{"needs_reverify": ["disease_key1", "disease_key2"]}\n'
    "List only disease_keys that genuinely need re-verification. "
    "If everything is consistent, return {\"needs_reverify\": []}. "
    "Be conservative — only flag clear problems."
)


async def global_review(table: FindingTable) -> list[str]:
    """Call Gemini once to review the full table. Returns list of disease_keys to re-verify.

    Only called when has_flags(table) is True. Fails soft (returns []) on any error.
    """
    api_key = os.environ.get("GENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return []

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return []

    table_json = table.to_json()
    prompt = (
        "Review this 18-finding verification table and return the disease_keys "
        f"that need re-verification:\n\n{table_json}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-pro"),
            contents=[
                types.Part.from_text(text=_REVIEW_SYSTEM),
                types.Part.from_text(text=prompt),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
                max_output_tokens=512,
            ),
        )
        data = json.loads(response.text)
        keys = data.get("needs_reverify", [])
        # Filter to valid disease_keys only
        return [k for k in keys if k in ROUTE_BY_KEY]
    except Exception:
        return []
