"""Conditional cross-check critic (Tầng 1).

A thin wrapper around Claude Sonnet 4.6 that, given the *contested* classifier
findings for one case, returns a short list of directives telling the orchestrator
to re-verify each finding with a tool/method DIFFERENT from the one it already used.

Everything here is fail-soft: any missing key, missing SDK, timeout or malformed
response returns an empty directive list, which the gate treats as "accept".
"""

from __future__ import annotations

import json
import os
from typing import Any

REFEREE_MODEL = "claude-sonnet-4-6"
MAX_DIRECTIVES = 4
REFEREE_TIMEOUT_SECONDS = 60.0

# Focal findings are best re-checked with a localising route (segmentation -> slice
# extraction -> slice VQA). Diffuse findings are best re-checked with whole-volume
# VQA + windowing. The critic must route each finding to a tool it has NOT used yet.
FOCAL_PATHOLOGIES = {
    "Pleural effusion",
    "Pericardial effusion",
    "Consolidation",
    "Lung nodule",
    "Cardiomegaly",
    "Medical material",
    "Lymphadenopathy",
}

REFEREE_SYSTEM = """You are a radiology QA referee. A zero-shot classifier and a drafted CT report \
disagree on some chest-CT findings. For each contested finding, issue ONE concise directive that \
makes the orchestrating agent RE-VERIFY the finding using a tool DIFFERENT from the ones it has \
already used for that finding (avoid repeating the same check).

Routing guidance:
- FOCAL findings (Pleural/Pericardial effusion, Consolidation, Lung nodule, Cardiomegaly, \
Medical material, Lymphadenopathy): prefer a localising route — `*_segmentation_tool` then \
`get_several_slices_from_segmentation` then `slice_vqa_tool`.
- DIFFUSE findings (Mosaic attenuation, Lung opacity, Peribronchial/Interlobular thickening, \
Bronchiectasis, Emphysema, Pulmonary fibrotic sequela, Atelectasis): prefer `ct_vqa_tool` plus \
`extract_slices_from_ct` and `windowing_tool`.
- If the finding was already checked with `ct_vqa_tool`, route to `slice_vqa_tool`/segmentation, \
and vice versa.

Each directive must name the pathology, state the concern (e.g. "classifier prob 0.55 but report \
omits it"), and name the specific tool to use next. Be terse and actionable. Do NOT decide the \
final answer yourself; only tell the agent what to double-check.

Respond with STRICT JSON and nothing else:
{"directives": ["<directive 1>", "<directive 2>"]}
At most %d directives. If nothing genuinely needs re-checking, return {"directives": []}.""" % (
    MAX_DIRECTIVES,
)


def _parse_directives(text: str) -> list[str]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :] if "{" in text else text
    try:
        data = json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            return []
        try:
            data = json.loads(text[start : end + 1])
        except Exception:
            return []
    if not isinstance(data, dict):
        return []
    directives = data.get("directives", [])
    if not isinstance(directives, list):
        return []
    return [str(d).strip() for d in directives if str(d).strip()][:MAX_DIRECTIVES]


async def request_referee_directives(
    contested: list[dict[str, Any]],
    report: str,
    tools_used: list[str],
) -> list[str]:
    """Return up to MAX_DIRECTIVES re-check directives, or [] (fail-soft → accept)."""
    api_key = os.environ.get("CLAUDE_API_KEY")
    if not api_key or not contested:
        return []

    try:
        from anthropic import AsyncAnthropic
    except Exception:
        return []

    for item in contested:
        item["finding_type"] = (
            "focal" if item.get("pathology") in FOCAL_PATHOLOGIES else "diffuse"
        )

    user_payload = json.dumps(
        {
            "contested_findings": contested,
            "tools_already_used": tools_used,
            "report_excerpt": report[:4000],
        },
        ensure_ascii=False,
    )

    try:
        client = AsyncAnthropic(api_key=api_key, timeout=REFEREE_TIMEOUT_SECONDS)
        response = await client.messages.create(
            model=REFEREE_MODEL,
            max_tokens=1024,
            system=REFEREE_SYSTEM,
            messages=[{"role": "user", "content": user_payload}],
        )
    except Exception:
        return []

    text = "".join(
        getattr(block, "text", "") for block in response.content
        if getattr(block, "type", None) == "text"
    )
    return _parse_directives(text)
