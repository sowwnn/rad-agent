"""Static routing table for the verify-first pipeline (v1stRad Mục 3 + 3b).

This is the single source of truth that maps each of the 18 CT-RATE pathologies to:
- its branch (2D Claude slice_vqa vs 3D CT-Chat ct_vqa),
- its cluster (C1..C6) — the unit of batched verification,
- the CT window + slice-set it should be inspected under,
- its canonical CT-RATE label (the exact string the RadBERT labeler scores against),
- free-text synonyms a VLM may emit, mapped back to the internal ``disease_key``.

Nothing here calls a model. The "intelligence" of the system lives in the quality of
this table — validate the 2D/3D split on a dev set before trusting it (R1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Core 18 CT-RATE labels scored by RadBERT (eval_f1.py:PATHOLOGIES_LIST).
# Report MUST use these exact strings (v1stRad R8).
CT_RATE_LABELS = [
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
]

# Extended set includes additional clinical findings not scored by RadBERT but
# reported in the output (e.g. Pneumothorax — absent from CT-RATE evaluation schema).
CANONICAL_LABELS = CT_RATE_LABELS + [
    "Pneumothorax",
]


@dataclass(frozen=True, slots=True)
class DiseaseRoute:
    disease_key: str          # snake_case internal id
    canonical_label: str      # exact CT-RATE label used in the report (R8)
    branch: str               # "2d" (Claude slice_vqa) | "3d" (CT-Chat ct_vqa)
    cluster: str              # C1..C6 — batched verification unit
    window: str               # CT window the slice-set is rendered under
    slice_set: str            # which slices to inspect (selection strategy key)
    synonyms: list[str] = field(default_factory=list)


# --- The table (v1stRad §3) -------------------------------------------------------
# Cluster boundary == window/slice-set boundary, NOT "merge to save calls" (§4 note).
ROUTES: tuple[DiseaseRoute, ...] = (
    # ── C1: lung parenchyma, lung window, 5 equidistant axial slices ──────────────
    DiseaseRoute("consolidation", "Consolidation", "2d", "C1", "lung", "parenchyma",
                 ["consolidation", "consolidative"]),
    DiseaseRoute("lung_opacity", "Lung opacity", "2d", "C1", "lung", "parenchyma",
                 ["opacity", "opacities", "ground-glass", "ground glass", "ggo"]),
    DiseaseRoute("atelectasis", "Atelectasis", "2d", "C1", "lung", "parenchyma",
                 ["atelectasis", "atelectatic", "collapse"]),
    DiseaseRoute("emphysema", "Emphysema", "2d", "C1", "lung", "parenchyma",
                 ["emphysema", "emphysematous"]),
    DiseaseRoute("mosaic_attenuation_pattern", "Mosaic attenuation pattern", "2d", "C1",
                 "lung", "parenchyma", ["mosaic", "mosaic attenuation"]),
    DiseaseRoute("interlobular_septal_thickening", "Interlobular septal thickening", "2d",
                 "C1", "lung", "parenchyma",
                 ["interlobular septal thickening", "septal thickening", "interlobular"]),
    DiseaseRoute("pneumothorax", "Pneumothorax", "2d", "C1", "lung", "parenchyma",
                 ["pneumothorax", "pneumothoraces", "air in pleural space", "pleural air"]),
    # ── C2: pleura / pericardium, mediastinal window, dependent + cardiac slices ──
    DiseaseRoute("pleural_effusion", "Pleural effusion", "2d", "C2", "mediastinal",
                 "dependent", ["pleural effusion", "pleural fluid", "effusion in pleural space"]),
    DiseaseRoute("pericardial_effusion", "Pericardial effusion", "2d", "C2", "mediastinal",
                 "cardiac", ["pericardial effusion", "pericardial fluid"]),
    # ── C3: calcification / material, mediastinal/bone window ─────────────────────
    DiseaseRoute("arterial_wall_calcification", "Arterial wall calcification", "2d", "C3",
                 "mediastinal", "aorta",
                 ["arterial wall calcification", "aortic calcification",
                  "vascular calcification", "atherosclerot"]),
    DiseaseRoute("coronary_artery_wall_calcification", "Coronary artery wall calcification",
                 "2d", "C3", "mediastinal", "cardiac",
                 ["coronary artery", "coronary calcification", "coronary calcium"]),
    DiseaseRoute("medical_material", "Medical material", "2d", "C3", "bone", "whole",
                 ["medical material", "device", "catheter", "tube", "line", "pacemaker",
                  "clip", "stent", "port", "wire"]),
    # ── C4: nodule / nodes, 3D CT-Chat ────────────────────────────────────────────
    DiseaseRoute("lung_nodule", "Lung nodule", "3d", "C4", "lung", "volume",
                 ["nodule", "nodular"]),
    DiseaseRoute("lymphadenopathy", "Lymphadenopathy", "3d", "C4", "mediastinal", "volume",
                 ["lymphadenopathy", "lymph node", "lymphadenopath", "enlarged node"]),
    # ── C5: heart size / hernia, 3D ───────────────────────────────────────────────
    DiseaseRoute("cardiomegaly", "Cardiomegaly", "3d", "C5", "mediastinal", "volume",
                 ["cardiomegaly", "enlarged heart", "cardiac enlargement", "heart is enlarged"]),
    DiseaseRoute("hiatal_hernia", "Hiatal hernia", "3d", "C5", "mediastinal", "volume",
                 ["hiatal hernia", "hiatus hernia"]),
    # ── C6: airway / fibrosis, 3D ─────────────────────────────────────────────────
    DiseaseRoute("bronchiectasis", "Bronchiectasis", "3d", "C6", "lung", "volume",
                 ["bronchiectasis", "bronchiectatic"]),
    DiseaseRoute("peribronchial_thickening", "Peribronchial thickening", "3d", "C6", "lung",
                 "volume", ["peribronchial thickening", "bronchial wall thickening", "peribronchial"]),
    DiseaseRoute("pulmonary_fibrotic_sequela", "Pulmonary fibrotic sequela", "3d", "C6", "lung",
                 "volume", ["fibrosis", "fibrotic", "scarring", "scar"]),
)

CLUSTERS = ("C1", "C2", "C3", "C4", "C5", "C6")

ROUTE_BY_KEY: dict[str, DiseaseRoute] = {r.disease_key: r for r in ROUTES}
ROUTE_BY_LABEL: dict[str, DiseaseRoute] = {r.canonical_label: r for r in ROUTES}


def routes_in_cluster(cluster: str) -> list[DiseaseRoute]:
    return [r for r in ROUTES if r.cluster == cluster]


def cluster_branch(cluster: str) -> str:
    """Return '2d' or '3d' for a cluster (all diseases in a cluster share a branch)."""
    return routes_in_cluster(cluster)[0].branch


def match_disease_key(text: str) -> str | None:
    """Map a VLM's free-text mention back to a disease_key via the synonym table.

    Returns the disease_key of the first route whose canonical label or any synonym
    is a substring of ``text`` (case-insensitive), else None.
    """
    low = text.lower()
    for route in ROUTES:
        if route.canonical_label.lower() in low:
            return route.disease_key
        for syn in route.synonyms:
            if syn in low:
                return route.disease_key
    return None


def _validate() -> None:
    keys = [r.disease_key for r in ROUTES]
    n = len(CANONICAL_LABELS)
    assert len(keys) == n, f"expected {n} routes, got {len(keys)}"
    assert len(set(keys)) == n, "duplicate disease_key"
    labels = {r.canonical_label for r in ROUTES}
    assert labels == set(CANONICAL_LABELS), (
        "routing labels drifted from CANONICAL_LABELS: "
        f"missing={set(CANONICAL_LABELS) - labels}, extra={labels - set(CANONICAL_LABELS)}"
    )
    for cluster in CLUSTERS:
        members = routes_in_cluster(cluster)
        assert members, f"empty cluster {cluster}"
        branches = {m.branch for m in members}
        assert len(branches) == 1, f"cluster {cluster} mixes branches {branches}"


_validate()
