"""Cluster definitions for the verify-first pipeline (v1stRad §4).

Each cluster groups diseases that share the same CT window + slice-set, so they
can be verified in a single multi-label VQA call.

Responsibilities of this module:
1. Slice selection: pick the right axial indices from the NIfTI volume.
2. Windowing: render each selected slice as a PNG in the cluster's CT window.
3. Prompt generation: build a multi-label JSON-answer prompt for the cluster.
4. Response parsing: map the VLM's JSON answer back to per-Finding updates.

Only 2D clusters (C1-C3) extract slices here — 3D clusters (C4-C6) pass the
full volume path directly to CT-Chat.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ── window preset map (routing uses "mediastinal", windowing_fn uses "mediastinum") ─
_WINDOW_MAP = {
    "lung": "lung",
    "mediastinal": "mediastinum",
    "mediastinum": "mediastinum",
    "bone": "bone",
}


# ── Cluster definitions (one per cluster, keyed by cluster id) ────────────────────

@dataclass(frozen=True)
class ClusterDef:
    cluster_id: str     # "C1".."C6"
    branch: str         # "2d" | "3d"
    window: str         # routing-side window name (mapped by _WINDOW_MAP for windowing_fn)
    n_slices: int       # number of slices to extract (2D only)
    slice_strategy: str # "equidistant" | "lower_third" | "cardiac" | "aorta" | "whole"
    disease_keys: tuple[str, ...]  # ordered list of diseases to ask about in this call


CLUSTER_DEFS: dict[str, ClusterDef] = {
    "C1": ClusterDef(
        cluster_id="C1",
        branch="2d",
        window="lung",
        n_slices=5,
        slice_strategy="equidistant",
        disease_keys=(
            "consolidation", "lung_opacity", "atelectasis",
            "emphysema", "mosaic_attenuation_pattern", "interlobular_septal_thickening",
        ),
    ),
    "C2": ClusterDef(
        cluster_id="C2",
        branch="2d",
        window="mediastinal",
        n_slices=4,
        slice_strategy="lower_third",   # effusion collects dependently
        disease_keys=("pleural_effusion", "pericardial_effusion"),
    ),
    "C3": ClusterDef(
        cluster_id="C3",
        branch="2d",
        window="mediastinal",
        n_slices=4,
        slice_strategy="aorta_cardiac",  # aortic + cardiac slices
        disease_keys=(
            "arterial_wall_calcification", "coronary_artery_wall_calcification", "medical_material",
        ),
    ),
    "C4": ClusterDef(
        cluster_id="C4",
        branch="3d",
        window="",      # CT-Chat receives the full volume
        n_slices=0,
        slice_strategy="volume",
        disease_keys=("lung_nodule", "lymphadenopathy"),
    ),
    "C5": ClusterDef(
        cluster_id="C5",
        branch="3d",
        window="",
        n_slices=0,
        slice_strategy="volume",
        disease_keys=("cardiomegaly", "hiatal_hernia"),
    ),
    "C6": ClusterDef(
        cluster_id="C6",
        branch="3d",
        window="",
        n_slices=0,
        slice_strategy="volume",
        disease_keys=("bronchiectasis", "peribronchial_thickening", "pulmonary_fibrotic_sequela"),
    ),
}


# ── Slice selection ───────────────────────────────────────────────────────────────

def select_slices(ct_path: str, cluster: ClusterDef) -> list[int]:
    """Return axial z-indices to extract for the cluster's slice strategy."""
    try:
        from tools.ct_utils import load_nifti
        ct_data, _ = load_nifti(ct_path)
    except Exception as exc:
        raise RuntimeError(f"Cannot load CT volume {ct_path}: {exc}") from exc

    n_z = ct_data.shape[-1]
    n = cluster.n_slices
    strategy = cluster.slice_strategy

    if strategy == "equidistant":
        # Evenly spaced across the full volume
        return [int((i / (n + 1)) * n_z) for i in range(1, n + 1)]

    elif strategy == "lower_third":
        # Pleural / pericardial effusion: dependent slices (lower 1/3)
        start = int(n_z * 0.05)     # avoid very bottom (diaphragm artifact)
        end = int(n_z * 0.40)
        return [int(start + (i / (n + 1)) * (end - start)) for i in range(1, n + 1)]

    elif strategy == "aorta_cardiac":
        # Arterial calcification + coronary: aortic arch + cardiac level
        # Upper quarter → aorta; middle → cardiac
        mid = n_z // 2
        q1 = int(n_z * 0.35)  # aortic arch region
        q2 = int(n_z * 0.55)  # cardiac level
        step = max(1, (q2 - q1) // (n - 1)) if n > 1 else 0
        return sorted(set([q1, q1 + step, mid, q2]))[:n]

    else:
        # fallback: equidistant
        return [int((i / (n + 1)) * n_z) for i in range(1, n + 1)]


def extract_windowed_pngs(
    ct_path: str,
    z_indices: list[int],
    window: str,
    out_dir: str | Path,
) -> list[str]:
    """Extract axial slices at z_indices, apply windowing, save as PNGs. Returns paths."""
    try:
        from tools.ct_utils import load_nifti
        from radagent.tools.windowing_tool import ct_windowing
    except ImportError:
        # When running from minimal_inference root with radagent on PYTHONPATH
        from tools.ct_utils import load_nifti
        from tools.windowing_tool import ct_windowing

    ct_data, _ = load_nifti(ct_path)
    from PIL import Image

    wmap = {"lung": (-600, 1500), "mediastinum": (50, 350), "bone": (300, 1500), "abdomen": (60, 350)}
    wc, ww = wmap.get(_WINDOW_MAP.get(window, window), (50, 350))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[str] = []
    for z in z_indices:
        slc = ct_data[:, :, z].astype(float)
        w_min, w_max = wc - ww / 2, wc + ww / 2
        slc = np.clip(slc, w_min, w_max)
        slc = (slc - w_min) / (w_max - w_min)
        slc_u8 = (slc * 255).astype(np.uint8)
        img = Image.fromarray(slc_u8)
        # Rotate to match conventional axial view (x=L/R, y=A/P)
        img = img.rotate(90, expand=True)
        png_path = str(out_dir / f"{window}_z{z:04d}.png")
        img.save(png_path)
        paths.append(png_path)
    return paths


# ── Prompt generation ─────────────────────────────────────────────────────────────

_C1_PROMPT = (
    "You are an expert radiologist. Examine these chest CT axial slices (lung window).\n"
    "For EACH finding below, determine if it is PRESENT or ABSENT based ONLY on what is "
    "visible in the provided images. Do NOT infer, assume, or use prior knowledge beyond "
    "what you can directly see.\n\n"
    "Return ONLY this JSON object (no markdown, no commentary):\n"
    "{\n"
    '  "consolidation":               {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "lung_opacity":                {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "atelectasis":                 {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "emphysema":                   {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "mosaic_attenuation_pattern":  {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "interlobular_septal_thickening": {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0}\n'
    "}\n"
    "Evidence must describe what you see (or explicitly state 'not identified'). "
    "Confidence 0=very uncertain, 1=very certain."
)

_C2_PROMPT = (
    "You are an expert radiologist. Examine these chest CT axial slices (mediastinal window, "
    "lower chest / cardiac level).\n"
    "For EACH finding below, determine if it is PRESENT or ABSENT based ONLY on what is "
    "visible in the provided images.\n\n"
    "Return ONLY this JSON object:\n"
    "{\n"
    '  "pleural_effusion":    {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "pericardial_effusion": {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0}\n'
    "}\n"
    "For pleural effusion: look for dependent crescentic hypodense collections. "
    "For pericardial effusion: look for fluid surrounding the cardiac silhouette. "
    "Evidence must describe what you see."
)

_C3_PROMPT = (
    "You are an expert radiologist. Examine these chest CT axial slices (mediastinal window, "
    "aortic arch and cardiac level).\n"
    "For EACH finding below, determine if it is PRESENT or ABSENT based ONLY on what is "
    "visible in the provided images.\n\n"
    "Return ONLY this JSON object:\n"
    "{\n"
    '  "arterial_wall_calcification":           {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "coronary_artery_wall_calcification":    {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "medical_material":                      {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0}\n'
    "}\n"
    "For arterial calcification: dense linear/arc foci along aortic or major vessel walls. "
    "For coronary calcification: bright foci along coronary artery course. "
    "For medical material: any implanted device (lines, tubes, pacemaker, clips, stents, ports). "
    "Evidence must describe what you see."
)

_C4_PROMPT = (
    "Analyze this chest CT volume. Answer:\n"
    "1. Are there any lung nodules? If yes, describe location and approximate size.\n"
    "2. Is there lymphadenopathy (enlarged lymph nodes >1 cm short axis)? If yes, describe location.\n"
    "Return ONLY this JSON:\n"
    "{\n"
    '  "lung_nodule":       {"present": true/false, "evidence": "<description or \'not identified\'>", "confidence": 0.0-1.0},\n'
    '  "lymphadenopathy":   {"present": true/false, "evidence": "<description or \'not identified\'>", "confidence": 0.0-1.0}\n'
    "}"
)

_C5_PROMPT = (
    "Analyze this chest CT volume. Answer:\n"
    "1. Is the heart enlarged (cardiomegaly)? Assess cardiac size relative to thoracic diameter.\n"
    "2. Is there a hiatal hernia (gastric fundus or bowel herniating through the esophageal hiatus)?\n"
    "Return ONLY this JSON:\n"
    "{\n"
    '  "cardiomegaly":   {"present": true/false, "evidence": "<description or \'not identified\'>", "confidence": 0.0-1.0},\n'
    '  "hiatal_hernia":  {"present": true/false, "evidence": "<description or \'not identified\'>", "confidence": 0.0-1.0}\n'
    "}"
)

_C6_PROMPT = (
    "Analyze this chest CT volume. Answer:\n"
    "1. Is there bronchiectasis (irreversible airway dilation, signet ring sign)?\n"
    "2. Is there peribronchial thickening (thickened bronchial walls)?\n"
    "3. Are there pulmonary fibrotic sequelae (reticulation, traction bronchiectasis, honeycombing, subpleural fibrosis)?\n"
    "Return ONLY this JSON:\n"
    "{\n"
    '  "bronchiectasis":             {"present": true/false, "evidence": "<description or \'not identified\'>", "confidence": 0.0-1.0},\n'
    '  "peribronchial_thickening":   {"present": true/false, "evidence": "<description or \'not identified\'>", "confidence": 0.0-1.0},\n'
    '  "pulmonary_fibrotic_sequela": {"present": true/false, "evidence": "<description or \'not identified\'>", "confidence": 0.0-1.0}\n'
    "}"
)

CLUSTER_PROMPTS: dict[str, str] = {
    "C1": _C1_PROMPT,
    "C2": _C2_PROMPT,
    "C3": _C3_PROMPT,
    "C4": _C4_PROMPT,
    "C5": _C5_PROMPT,
    "C6": _C6_PROMPT,
}


def get_prompt(cluster_id: str) -> str:
    return CLUSTER_PROMPTS[cluster_id]


# ── Response parsing ──────────────────────────────────────────────────────────────

def _clean_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


def _parse_ctchat_freeform(cluster_id: str, text: str) -> dict[str, dict[str, Any]]:
    """Fallback parser for CT-Chat's numbered freeform answers.

    CT-Chat ignores JSON format instructions and returns numbered text like:
      "1. Yes, there are lung nodules in the right upper lobe..."
      "2. No lymphadenopathy is identified."
    Maps each numbered answer to the corresponding disease key in order.
    """
    import re
    cluster_def = CLUSTER_DEFS[cluster_id]
    # Split on numbered items "1. ...", "2. ...", etc.
    parts = re.split(r"\n?\s*\d+\.\s+", text.strip())
    parts = [p.strip() for p in parts if p.strip()]

    result: dict[str, dict[str, Any]] = {}
    for i, key in enumerate(cluster_def.disease_keys):
        answer = parts[i] if i < len(parts) else ""
        low = answer.lower()
        # Detect negation patterns first; otherwise assume positive if "yes" present.
        negative_patterns = (
            "no ", "not ", "no evidence", "cannot be identified", "not identified",
            "not seen", "not present", "absent", "none identified",
        )
        if any(low.startswith(p) or f" {p}" in low for p in negative_patterns):
            present = False
            confidence = 0.75
        elif "yes" in low or "there is" in low or "there are" in low or "identified" in low:
            present = True
            confidence = 0.75
        else:
            present = False
            confidence = 0.5
        result[key] = {"present": present, "evidence": answer, "confidence": confidence}
    return result


def parse_cluster_response(cluster_id: str, raw_output: str) -> dict[str, dict[str, Any]]:
    """Parse VLM JSON response for a cluster into per-disease result dicts.

    Returns: {disease_key: {"present": bool, "evidence": str, "confidence": float}}
    On parse failure for JSON: tries freeform parser for CT-Chat numbered answers.
    """
    try:
        data = json.loads(_clean_json(raw_output))
    except json.JSONDecodeError:
        import re
        m = re.search(r"\{.*\}", raw_output, re.DOTALL)
        if not m:
            return _parse_ctchat_freeform(cluster_id, raw_output)
        try:
            data = json.loads(m.group(0))
        except Exception:
            return _parse_ctchat_freeform(cluster_id, raw_output)

    result: dict[str, dict[str, Any]] = {}
    cluster_def = CLUSTER_DEFS[cluster_id]
    for key in cluster_def.disease_keys:
        if key not in data:
            continue
        entry = data[key]
        if not isinstance(entry, dict):
            continue
        result[key] = {
            "present": bool(entry.get("present", False)),
            "evidence": str(entry.get("evidence", "")).strip(),
            "confidence": float(entry.get("confidence", 0.5)),
        }
    return result
