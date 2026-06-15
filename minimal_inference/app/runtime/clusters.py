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
            "pneumothorax",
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
    # ── 3D clusters (CT-Chat full-volume) ────────────────────────────────────────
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
    # ── 2D companions for C4-C6 (used by dual-mode arbitration) ─────────────────
    "C4_2D": ClusterDef(
        cluster_id="C4_2D",
        branch="2d",
        window="lung",
        n_slices=6,
        slice_strategy="equidistant",
        disease_keys=("lung_nodule", "lymphadenopathy"),
    ),
    "C5_2D": ClusterDef(
        cluster_id="C5_2D",
        branch="2d",
        window="mediastinal",
        n_slices=4,
        slice_strategy="aorta_cardiac",  # covers cardiac + lower chest for hiatal hernia
        disease_keys=("cardiomegaly", "hiatal_hernia"),
    ),
    "C6_2D": ClusterDef(
        cluster_id="C6_2D",
        branch="2d",
        window="lung",
        n_slices=6,
        slice_strategy="equidistant",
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
        # Pleural / pericardial effusion: cover lower half to capture dependent fluid.
        # Using 5%-60% avoids diaphragm artifacts at the very bottom while still
        # covering the mid-chest where large effusions are most visible.
        start = int(n_z * 0.05)
        end = int(n_z * 0.60)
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

_CONFIDENCE_GUIDE = (
    "CONFIDENCE: reflects certainty of your decision (present OR absent).\n"
    "  0.95 = unmistakably clear  |  0.80 = confident (typical)  "
    "|  0.65 = probable but ambiguous  |  0.50 = genuine 50/50 toss-up (rare)\n"
    "A clearly normal scan should score ≥ 0.80, NOT 0.50. Use 0.50 only when truly undecidable."
)

_C1_PROMPT = (
    "You are an expert radiologist. Examine these chest CT axial slices (lung window).\n"
    "For EACH finding below, determine if it is PRESENT or ABSENT based ONLY on what is "
    "directly visible in the provided images.\n\n"
    "DEFINITIONS (use these strictly):\n"
    "- consolidation: homogeneous airspace opacity obscuring vessels/bronchi (NOT ground-glass).\n"
    "- lung_opacity: ground-glass opacity — hazy increased attenuation, vessels still visible.\n"
    "- atelectasis: volume loss with linear/plate-like or lobar collapse, pleural-based densities.\n"
    "- emphysema: areas of abnormally LOW attenuation with destroyed walls or bullae.\n"
    "- mosaic_attenuation_pattern: geographic regions of alternating high/low attenuation, distinct borders.\n"
    "- interlobular_septal_thickening: thickened lines forming polygonal patterns (Kerley B lines).\n"
    "- pneumothorax: air in the pleural space — absence of lung markings peripheral to a visible pleural line.\n\n"
    "IMPORTANT: Be conservative. Only mark present=true when the finding is clearly and "
    "unambiguously visible. If borderline, prefer present=false.\n\n"
    + _CONFIDENCE_GUIDE + "\n\n"
    "Return ONLY this JSON object (no markdown, no code fences, no text outside the JSON):\n"
    "{\n"
    '  "consolidation":               {"present": true/false, "evidence": "<one sentence describing what you see>", "confidence": 0.0-1.0},\n'
    '  "lung_opacity":                {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "atelectasis":                 {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "emphysema":                   {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "mosaic_attenuation_pattern":  {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "interlobular_septal_thickening": {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "pneumothorax":                {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0}\n'
    "}\n"
    'If absent, set evidence to "not identified".'
)

_C2_PROMPT = (
    "You are an expert radiologist. Examine these chest CT axial slices (mediastinal window, "
    "lower chest / cardiac level).\n"
    "For EACH finding below, determine if it is PRESENT or ABSENT based ONLY on what is "
    "directly visible in the provided images.\n\n"
    "DEFINITIONS:\n"
    "- pleural_effusion: dependent crescentic hypodense (fluid) collection in the pleural space. "
    "A thin rim ≥ a few mm is sufficient. Note: normal dependent layering of atelectasis is NOT effusion.\n"
    "- pericardial_effusion: fluid collection surrounding the cardiac silhouette within the pericardial sac. "
    "Must be clearly circumferential or at least focal hypodense fluid around the heart — "
    "do NOT confuse with normal pericardial fat.\n\n"
    "IMPORTANT: Be conservative. Only mark present=true when clearly visible. "
    "If borderline, prefer present=false.\n\n"
    + _CONFIDENCE_GUIDE + "\n\n"
    "Return ONLY this JSON object (no markdown, no code fences, no text outside the JSON):\n"
    "{\n"
    '  "pleural_effusion":    {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "pericardial_effusion": {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0}\n'
    "}\n"
    'If absent, set evidence to "not identified".'
)

_C3_PROMPT = (
    "You are an expert radiologist. Examine these chest CT axial slices (mediastinal window, "
    "aortic arch and cardiac level).\n"
    "For EACH finding below, determine if it is PRESENT or ABSENT based ONLY on what is "
    "directly visible in the provided images.\n\n"
    "DEFINITIONS:\n"
    "- arterial_wall_calcification: dense (bright white) linear or arc-shaped foci along the "
    "wall of the aorta or other major vessels (not coronary arteries). Atherosclerotic calcification.\n"
    "- coronary_artery_wall_calcification: bright punctate or arc-shaped calcific foci specifically "
    "along the coronary artery course (LAD, RCA, LCX). Distinguished from aortic calcification by location.\n"
    "- medical_material: any clearly artificial implanted object — surgical clips, lines, tubes, "
    "pacemaker leads, stents, ports, wires. Must be clearly hardware, not a vessel or bone.\n\n"
    "IMPORTANT: Be conservative. Only mark present=true when the finding is clearly and "
    "unambiguously visible. If borderline, prefer present=false.\n\n"
    + _CONFIDENCE_GUIDE + "\n\n"
    "Return ONLY this JSON object (no markdown, no code fences, no text outside the JSON):\n"
    "{\n"
    '  "arterial_wall_calcification":           {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "coronary_artery_wall_calcification":    {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "medical_material":                      {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0}\n'
    "}\n"
    'If absent, set evidence to "not identified".'
)

_C4_PROMPT = (
    "Examine this chest CT volume and assess the following findings.\n"
    "Most chest CTs are normal — do NOT assume findings are present.\n\n"
    "1. lung_nodule: Look for any discrete rounded/oval opacity (focal lung lesion).\n"
    "   - Check all lobes systematically: upper lobes (common site), middle lobe / lingula, lower lobes.\n"
    "   - Solid, part-solid, and pure ground-glass lesions all count.\n"
    "   - Size does NOT matter: a focal lesion > 3 cm (a 'mass') still counts as present here.\n"
    "   - Do NOT count: vessels on end (lack of branching on adjacent slices), mucus plugs in airways.\n"
    "   State present=true ONLY if a nodule is clearly visible; otherwise present=false.\n\n"
    "2. lymphadenopathy: Actively inspect EACH of these stations:\n"
    "   - Paratracheal (right: stations 2R, 4R; left: 2L, 4L)\n"
    "   - Subcarinal (station 7: below the carina)\n"
    "   - Hilar (stations 10R, 10L: adjacent to mainstem bronchi)\n"
    "   - Aortopulmonary window (station 5)\n"
    "   A node is enlarged when its SHORT-AXIS diameter clearly exceeds 1 cm.\n"
    "   State present=true if ANY single station has a clearly enlarged node; otherwise present=false.\n\n"
    "Return ONLY this JSON (no markdown):\n"
    "{\n"
    '  "lung_nodule":     {"present": true/false, "evidence": "<location + size or \'not identified\'>", "confidence": 0.0-1.0},\n'
    '  "lymphadenopathy": {"present": true/false, "evidence": "<station + size or \'not identified\'>", "confidence": 0.0-1.0}\n'
    "}"
)

_C5_PROMPT = (
    "Examine this chest CT volume and assess the following findings.\n"
    "Most chest CTs are normal — do NOT assume findings are present.\n\n"
    "1. cardiomegaly: On axial slices, the heart should not occupy more than half the transverse\n"
    "   thoracic diameter. State present=true ONLY when the cardiac silhouette clearly exceeds this;\n"
    "   otherwise present=false.\n\n"
    "2. hiatal_hernia: Hiatal hernias are COMMON — actively look for them.\n"
    "   Check the region BEHIND the heart and ABOVE the diaphragm (posterior mediastinum at the\n"
    "   level of the esophageal hiatus). ANY of these appearances counts:\n"
    "   - Gas-containing structure (stomach/bowel) in the posterior mediastinum\n"
    "   - Fluid-filled stomach above the diaphragm\n"
    "   - Soft-tissue/fat herniation through the hiatus (paraesophageal type)\n"
    "   - Small sliding hernia: cardia/fundus above the diaphragmatic crura\n"
    "   IMPORTANT: Do not require a large or obvious hernia — even a small hiatal hernia counts.\n"
    "   State present=true if any herniated structure is visible; otherwise present=false.\n\n"
    "Return ONLY this JSON (no markdown):\n"
    "{\n"
    '  "cardiomegaly":  {"present": true/false, "evidence": "<cardiac width vs thorax or \'not identified\'>", "confidence": 0.0-1.0},\n'
    '  "hiatal_hernia": {"present": true/false, "evidence": "<type + location or \'not identified\'>", "confidence": 0.0-1.0}\n'
    "}"
)

_C6_PROMPT = (
    "Examine this chest CT volume and assess the following findings.\n"
    "Most chest CTs are normal — do NOT assume findings are present.\n\n"
    "1. bronchiectasis: Assess bronchial caliber throughout the lungs. "
    "State present=true ONLY if airways are clearly wider than their accompanying pulmonary artery or show cystic dilation; otherwise present=false.\n"
    "2. peribronchial_thickening: Assess bronchial wall thickness. "
    "State present=true ONLY if walls are clearly and abnormally thickened beyond normal; otherwise present=false.\n"
    "3. pulmonary_fibrotic_sequela: Assess lung architecture for fibrosis. "
    "State present=true ONLY if there is clear reticulation, honeycombing, or traction bronchiectasis; otherwise present=false.\n\n"
    "Return ONLY this JSON (no markdown):\n"
    "{\n"
    '  "bronchiectasis":             {"present": true/false, "evidence": "<one sentence — if absent write: not identified>", "confidence": 0.0-1.0},\n'
    '  "peribronchial_thickening":   {"present": true/false, "evidence": "<one sentence — if absent write: not identified>", "confidence": 0.0-1.0},\n'
    '  "pulmonary_fibrotic_sequela": {"present": true/false, "evidence": "<one sentence — if absent write: not identified>", "confidence": 0.0-1.0}\n'
    "}"
)

_C4_2D_PROMPT = (
    "You are an expert radiologist. Examine these chest CT axial slices (lung window).\n"
    "For EACH finding below, determine if it is PRESENT or ABSENT based ONLY on what is "
    "directly visible in the provided images.\n\n"
    "DEFINITIONS:\n"
    "- lung_nodule: any discrete rounded or oval opacity (focal lung lesion), clearly separated "
    "from adjacent structures. Solid, part-solid, or ground-glass, not an artifact. Size does NOT "
    "matter — a focal lesion > 3 cm (a 'mass') still counts as present.\n"
    "- lymphadenopathy: enlarged lymph nodes visible as soft-tissue masses in the mediastinum "
    "or hilar regions. On lung window, they appear as dense rounded structures at mediastinal "
    "or hilar locations.\n\n"
    "IMPORTANT: Be conservative. Only mark present=true when the finding is clearly and "
    "unambiguously visible. If borderline, prefer present=false.\n\n"
    + _CONFIDENCE_GUIDE + "\n\n"
    "Return ONLY this JSON (no markdown, no code fences):\n"
    "{\n"
    '  "lung_nodule":     {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "lymphadenopathy": {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0}\n'
    '}\nIf absent, set evidence to "not identified".'
)

_C5_2D_PROMPT = (
    "You are an expert radiologist. Examine these chest CT axial slices (mediastinal window, "
    "cardiac and lower chest level).\n"
    "For EACH finding below, determine if it is PRESENT or ABSENT based ONLY on what is "
    "directly visible in the provided images.\n\n"
    "DEFINITIONS:\n"
    "- cardiomegaly: enlarged cardiac silhouette relative to the thoracic cavity. On axial CT "
    "the heart should not occupy more than half the transverse diameter of the thorax.\n"
    "- hiatal_hernia: stomach or bowel herniating through the esophageal hiatus, appearing as "
    "a gas- or fluid-containing structure in the posterior mediastinum/lower chest behind the heart.\n\n"
    "IMPORTANT: Be conservative. Only mark present=true when clearly visible. "
    "If borderline, prefer present=false.\n\n"
    + _CONFIDENCE_GUIDE + "\n\n"
    "Return ONLY this JSON (no markdown, no code fences):\n"
    "{\n"
    '  "cardiomegaly":  {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "hiatal_hernia": {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0}\n'
    '}\nIf absent, set evidence to "not identified".'
)

_C6_2D_PROMPT = (
    "You are an expert radiologist. Examine these chest CT axial slices (lung window).\n"
    "For EACH finding below, determine if it is PRESENT or ABSENT based ONLY on what is "
    "directly visible in the provided images.\n\n"
    "DEFINITIONS:\n"
    "- bronchiectasis: abnormal, irreversible bronchial dilation. Airways appear wider than "
    "their accompanying pulmonary artery, or show cylindrical/varicoid/cystic dilation.\n"
    "- peribronchial_thickening: abnormal thickening of bronchial walls, visible as dense "
    "concentric rings around airway lumens, beyond what is normal.\n"
    "- pulmonary_fibrotic_sequela: signs of established lung fibrosis — fine reticulation, "
    "honeycombing (clustered cystic spaces), or irregular distortion of lung architecture, "
    "predominantly subpleural or basal.\n\n"
    "IMPORTANT: Be conservative. Only mark present=true when the finding is clearly and "
    "unambiguously visible. If borderline, prefer present=false.\n\n"
    + _CONFIDENCE_GUIDE + "\n\n"
    "Return ONLY this JSON (no markdown, no code fences):\n"
    "{\n"
    '  "bronchiectasis":             {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "peribronchial_thickening":   {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0},\n'
    '  "pulmonary_fibrotic_sequela": {"present": true/false, "evidence": "<one sentence>", "confidence": 0.0-1.0}\n'
    '}\nIf absent, set evidence to "not identified".'
)

CLUSTER_PROMPTS: dict[str, str] = {
    "C1": _C1_PROMPT,
    "C2": _C2_PROMPT,
    "C3": _C3_PROMPT,
    "C4": _C4_PROMPT,
    "C5": _C5_PROMPT,
    "C6": _C6_PROMPT,
    "C4_2D": _C4_2D_PROMPT,
    "C5_2D": _C5_2D_PROMPT,
    "C6_2D": _C6_2D_PROMPT,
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
        elif (
            "yes" in low or "there is" in low or "there are" in low
            or "identified" in low or "is present" in low or "are present" in low
            or "present." in low or "present," in low
        ):
            present = True
            confidence = 0.75
        else:
            present = False
            confidence = 0.5
        result[key] = {"present": present, "evidence": answer, "confidence": confidence}
    return result


def _repair_json(text: str) -> str:
    """Best-effort repair of truncated JSON (e.g. CT-Chat dropping the closing `}`)."""
    text = text.strip()
    # Count unmatched braces and append missing closing braces
    open_count = text.count("{")
    close_count = text.count("}")
    missing = open_count - close_count
    if missing > 0:
        text = text + "}" * missing
    return text


def parse_cluster_response(cluster_id: str, raw_output: str) -> dict[str, dict[str, Any]]:
    """Parse VLM JSON response for a cluster into per-disease result dicts.

    Returns: {disease_key: {"present": bool, "evidence": str, "confidence": float}}
    On parse failure for JSON: tries freeform parser for CT-Chat numbered answers.
    """
    cleaned = _clean_json(raw_output)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try repairing truncated JSON (CT-Chat commonly drops closing braces)
        try:
            data = json.loads(_repair_json(cleaned))
        except json.JSONDecodeError:
            import re
            m = re.search(r"\{.*\}", raw_output, re.DOTALL)
            if not m:
                return _parse_ctchat_freeform(cluster_id, raw_output)
            try:
                data = json.loads(m.group(0))
            except Exception:
                try:
                    data = json.loads(_repair_json(m.group(0)))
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
