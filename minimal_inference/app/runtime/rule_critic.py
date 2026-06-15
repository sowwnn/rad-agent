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

# Classifier probability thresholds (mirrors the gate in old agent_runtime).
CONFLICT_LOW = 0.05   # classifier says very unlikely but VQA positive → conflict
CONFLICT_HIGH = 0.70  # classifier says very likely but VQA negative → conflict

# Pathologies where the 2D slice VQA is trusted over the classifier when they conflict.
_2D_TRUSTED = {
    "pleural_effusion", "pericardial_effusion", "consolidation",
    "lung_opacity", "atelectasis", "emphysema", "mosaic_attenuation_pattern",
    "interlobular_septal_thickening", "arterial_wall_calcification",
    "coronary_artery_wall_calcification", "medical_material",
}
# 3D-native: trust classifier / ct_vqa over 2D slice impression.
_3D_TRUSTED = {
    "lung_nodule", "lymphadenopathy", "cardiomegaly", "hiatal_hernia",
    "bronchiectasis", "peribronchial_thickening", "pulmonary_fibrotic_sequela",
}


# ── Stage 7a ───────────────────────────────────────────────────────────────────────

def rule_critic(table: FindingTable) -> FindingTable:
    """Apply hard rules, set conflict_flag in-place. Returns the same table."""
    for f in table.all():
        f.conflict_flag = False  # reset before re-checking

        # Rule 1: positive but no evidence text
        if f.status == "positive" and not f.evidence.strip():
            f.conflict_flag = True
            continue

        # Rule 2: classifier prob very low but VQA says positive
        if (
            f.classifier_prob > 0.0
            and f.classifier_prob < CONFLICT_LOW
            and f.status == "positive"
        ):
            f.conflict_flag = True
            continue

        # Rule 3: classifier prob very high but VQA says negative
        if (
            f.classifier_prob > CONFLICT_HIGH
            and f.status == "negative"
        ):
            f.conflict_flag = True
            continue

        # Rule 4: tool reported but status still unverified (shouldn't happen in normal flow)
        if f.trace.tool != "none" and f.status == "unverified":
            f.conflict_flag = True

    return table


# ── Stage 7b ───────────────────────────────────────────────────────────────────────

def resolve_conflicts(table: FindingTable) -> FindingTable:
    """Apply deterministic routing-aware resolution. Returns same table.

    Conflict cases:
    - 2D-friendly diseases: trust slice_vqa → clear flag, keep VQA status.
    - 3D diseases: trust ct_vqa / classifier → update to classifier signal or uncertain.
    - Cannot resolve → leave status="uncertain", keep flag for 7c.
    """
    for f in table.all():
        if not f.conflict_flag:
            continue

        # Rule 1 flag (no evidence) always goes to uncertain — nothing to resolve.
        if f.status == "positive" and not f.evidence.strip():
            f.status = "uncertain"
            continue

        key = f.disease_key
        prob = f.classifier_prob
        vqa_positive = f.status == "positive"
        vqa_negative = f.status == "negative"

        if key in _2D_TRUSTED:
            # Trust the slice_vqa result; classifier disagreement is noise for 2D findings.
            f.conflict_flag = False  # resolved — keep current VQA status

        elif key in _3D_TRUSTED:
            if vqa_negative and prob > CONFLICT_HIGH:
                # Classifier strongly positive but ct_vqa said no → uncertain
                f.status = "uncertain"
            elif vqa_positive and prob < CONFLICT_LOW:
                # ct_vqa positive but classifier very sure it's absent → uncertain
                f.status = "uncertain"
            else:
                f.conflict_flag = False  # minor disagreement, keep ct_vqa

        else:
            # Fallback: unresolvable → uncertain
            f.status = "uncertain"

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
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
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
