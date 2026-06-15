"""Gemini report writer for the verify-first pipeline (v1stRad §8).

Single paid Gemini call that turns the 18-finding table into a structured
radiology report (Findings + Impression).

Critical constraints (R4 + R8):
1. Every positive finding MUST use the exact canonical CT-RATE label.
2. All 18 pathologies must be addressed (coverage guarantee).
3. No claim beyond the supplied evidence (anti-hallucination).
4. Output includes a trace-map: each affirmative sentence → disease_key → tool_call_id.
"""

from __future__ import annotations

import json
import os

from app.runtime.finding_table import FindingTable

_SYSTEM_PROMPT = """\
You are a radiologist writing a structured chest CT report from a verified finding table.

STRICT RULES — follow exactly:
1. COVERAGE: Address all 18 pathologies. Positive findings get a sentence; negative \
findings may be omitted or grouped as "No [findings] identified."
2. TERMINOLOGY (critical for scoring): For every POSITIVE finding, use the EXACT \
canonical label from the table field "canonical_label". Do not paraphrase. You may add \
location/severity description AFTER the canonical label, but the canonical label string \
itself MUST appear verbatim. Example: "Pleural effusion, moderate, left-sided." — NOT \
"left pleural fluid" or "fluid in the pleural space."
3. NO HALLUCINATION: Only state findings supported by the evidence in the table. \
Do not infer, speculate, or add findings not in the table or extra_draft.
4. UNCERTAIN findings: mention briefly as "possible [canonical_label], cannot be \
excluded" — do not state as definitive positive or negative.
5. EXTRA FINDINGS: If extra_draft contains findings not in the 18-disease set, include \
them in a brief "Additional findings" subsection.

OUTPUT FORMAT — return ONLY this JSON (no markdown):
{
  "findings": "<paragraph(s) — one sentence per positive or uncertain finding>",
  "impression": "<2-4 sentence summary of key positive and uncertain findings>",
  "trace_map": [
    {"sentence_fragment": "<first few words of the sentence>", "disease_key": "<key>", "tool_call_id": "<id>"}
  ]
}
The trace_map must have one entry for every positive/uncertain sentence in findings.
"""


def _build_user_prompt(table: FindingTable, extra_draft: str) -> str:
    summary = table.as_text_summary()
    table_json = table.to_json()
    parts = [
        "## Verified 18-Finding Table (use this as sole source of truth):\n",
        summary,
        "\n\n## Full table with trace (for trace_map construction):\n",
        table_json,
    ]
    if extra_draft.strip():
        parts += [
            "\n\n## CT-Chat free-form draft (extra findings outside the 18-disease set only):\n",
            extra_draft.strip(),
        ]
    return "".join(parts)


async def write_report(table: FindingTable, extra_draft: str = "") -> str:
    """Call Gemini to write the final report. Returns the findings + impression text.

    Fails soft: if Gemini is unavailable, returns a plain-text fallback from the table.
    """
    api_key = os.environ.get("GENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return _fallback_report(table)

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return _fallback_report(table)

    user_prompt = _build_user_prompt(table, extra_draft)

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-pro"),
            contents=[
                types.Part.from_text(text=_SYSTEM_PROMPT),
                types.Part.from_text(text=user_prompt),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
                max_output_tokens=2048,
            ),
        )
        raw = response.text.strip()
        data = json.loads(raw)
        findings = data.get("findings", "").strip()
        impression = data.get("impression", "").strip()
        trace_map = data.get("trace_map", [])
        return _format_report(findings, impression, trace_map)

    except Exception:
        return _fallback_report(table)


def _format_report(findings: str, impression: str, trace_map: list) -> str:
    lines = ["FINDINGS:", findings, "", "IMPRESSION:", impression]
    if trace_map:
        lines += ["", "FINDING-TO-TRACE MAP:"]
        for entry in trace_map:
            lines.append(
                f"  [{entry.get('disease_key', '?')}] "
                f"{entry.get('sentence_fragment', '')} "
                f"→ {entry.get('tool_call_id', '?')}"
            )
    return "\n".join(lines)


def _fallback_report(table: FindingTable) -> str:
    """Minimal text report when Gemini is unavailable — still uses canonical labels."""
    positives = table.positives()
    uncertains = [f for f in table.all() if f.status == "uncertain"]

    lines = ["FINDINGS:"]
    if positives:
        for f in positives:
            lines.append(f"{f.canonical_label}. {f.evidence}".strip())
    if uncertains:
        for f in uncertains:
            lines.append(f"Possible {f.canonical_label}, cannot be excluded. {f.evidence}".strip())
    if not positives and not uncertains:
        lines.append("No significant acute cardiopulmonary findings identified.")

    lines += ["", "IMPRESSION:"]
    if positives or uncertains:
        labels = [f.canonical_label for f in positives]
        if uncertains:
            labels += [f"possible {f.canonical_label}" for f in uncertains]
        if len(labels) == 1:
            impression = f"{labels[0]} identified. Clinical correlation recommended."
        elif len(labels) <= 4:
            impression = f"{', '.join(labels[:-1])} and {labels[-1]} identified. Clinical correlation recommended."
        else:
            impression = (
                f"Multiple findings identified including {labels[0]}, {labels[1]}, "
                f"and {len(labels) - 2} additional abnormalit{'y' if len(labels) - 2 == 1 else 'ies'}. "
                "Clinical correlation recommended."
            )
        lines.append(impression)
    else:
        lines.append("No significant acute cardiopulmonary findings identified.")
    return "\n".join(lines)
