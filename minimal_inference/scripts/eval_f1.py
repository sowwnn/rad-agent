"""
Standalone F1 evaluation for CT-RATE batch inference output.
Reads trajectory JSONs, extracts generated reports, compares against GT using
RadBERT-based CTPathologyClassifier. Prints + saves micro/macro F1.

Run with ctchat-tools-runtime python (has torch, transformers, sklearn).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, classification_report
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

PATHOLOGIES_LIST = [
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


class CTPathologyClassifier(nn.Module):
    def __init__(self, model_path: str, device: str = "cuda:0"):
        super().__init__()
        self.device = device
        config = AutoConfig.from_pretrained("zzxslp/RadBERT-RoBERTa-4m")
        self.model = AutoModel.from_pretrained("zzxslp/RadBERT-RoBERTa-4m", config=config)
        self.classifier = nn.Linear(self.model.config.hidden_size, 18)
        state = torch.load(model_path, map_location="cpu")
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing:
            print(f"[eval-f1] missing keys: {missing}")
        self.to(device)
        self.eval()

    def predict_binary(self, batch: dict) -> dict:
        results = {}
        for key in ("predicted", "ground_truth"):
            ids = batch[key]["input_ids"].squeeze(1).to(self.device)
            mask = batch[key]["attention_mask"].squeeze(1).to(self.device)
            with torch.no_grad():
                out = self.model(input_ids=ids, attention_mask=mask)
                logits = torch.sigmoid(self.classifier(out.pooler_output))
            results[key] = (logits.detach() > 0.5).cpu()
        results["volume_id"] = batch["volume_id"]
        return results


class ReportDataset(Dataset):
    def __init__(self, gt_dict: Dict[str, str], pred_dict: Dict[str, str], max_length: int = 512):
        self.tokenizer = AutoTokenizer.from_pretrained(
            "zzxslp/RadBERT-RoBERTa-4m", do_lower_case=True
        )
        self.max_length = max_length
        self.ids = list(pred_dict.keys())
        self.gt = gt_dict
        self.pred = pred_dict

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        vid = self.ids[idx]
        enc = lambda text: self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
        )
        return {
            "volume_id": vid,
            "predicted": enc(self.pred[vid]),
            "ground_truth": enc(self.gt.get(vid, "")),
        }


def load_gt(gt_path: Path, split: str) -> Dict[str, str]:
    with gt_path.open() as f:
        data = json.load(f)
    result = {}
    for sample in data:
        image_id = sample["image"].split(".nii")[0]
        result[image_id] = sample["conversations"][1]["value"]
    return result


def _extract_answer(content: str) -> str:
    """Pull the final_answer text out of an assistant message.

    The orchestrator's last message may be raw JSON, a ```json fenced block,
    or a JSON object preceded by prose. Try each, return "" if none parse.
    """
    if not isinstance(content, str):
        return ""
    candidates = []
    fenced = re.search(r"```(?:json)?\s*(.*?)```", content, re.S)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(content.strip())
    # Mirror the orchestrator's parser: the final_answer JSON is sometimes
    # emitted raw (unfenced) after a prose preamble, so dig out the outermost
    # {...} block too. strict=False tolerates literal newlines in string values.
    brace = re.search(r"\{.*\}", content, re.S)
    if brace:
        candidates.append(brace.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand, strict=False)
        except json.JSONDecodeError:
            try:
                obj, _ = json.JSONDecoder(strict=False).raw_decode(cand)
            except json.JSONDecodeError:
                continue
        if isinstance(obj, dict) and obj.get("action") == "final_answer":
            ans = obj.get("answer", "")
            return ans if isinstance(ans, str) else ""
    return ""


def load_trajectories(trajectory_dir: Path) -> Dict[str, str]:
    result = {}
    skipped = []
    for path in trajectory_dir.glob("*.json"):
        stem = path.stem
        image_id = stem.split("_trajectory")[0] if "_trajectory" in stem else stem.split("_result")[0]
        answer = ""
        try:
            data = json.loads(path.read_text())
            # Scan all items for final_answer (handles both old agentic and
            # verify-first formats where the assistant item may not be last).
            for item in reversed(data):
                if not isinstance(item, dict):
                    continue
                candidate = _extract_answer(item.get("content", ""))
                if candidate.strip():
                    answer = candidate
                    break
        except Exception:
            answer = ""
        if answer.strip():
            result[image_id] = answer
        else:
            skipped.append(image_id)

    if skipped:
        print(f"[eval-f1] skipping {len(skipped)} case(s) with no parseable final_answer: {sorted(skipped)}")

    return result


def compute_f1(output_dir: Path, gt_path: Path, split: str, radbert_path: Path, batch_size: int = 16) -> dict:
    print("[eval-f1] loading ground truth")
    gt = load_gt(gt_path, split)

    print("[eval-f1] loading trajectories")
    pred = load_trajectories(output_dir / "trajectory")

    shared = {k for k in pred if k in gt}
    print(f"[eval-f1] {len(shared)} paired cases (gt={len(gt)}, pred={len(pred)})")
    if not shared:
        print("[eval-f1] ERROR: no shared IDs between GT and predictions")
        return {}

    gt_shared = {k: gt[k] for k in shared}
    pred_shared = {k: pred[k] for k in shared}

    print(f"[eval-f1] loading RadBERT classifier from {radbert_path}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = CTPathologyClassifier(str(radbert_path), device=device)

    dataset = ReportDataset(gt_shared, pred_shared)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    all_gt, all_pred = [], []
    for i, batch in enumerate(loader):
        out = model.predict_binary(batch)
        all_gt.append(out["ground_truth"])
        all_pred.append(out["predicted"])
        print(f"[eval-f1] {min((i+1)*batch_size, len(shared))}/{len(shared)}", end="\r", flush=True)
    print()

    gt_labels = torch.cat(all_gt).numpy()
    pred_labels = torch.cat(all_pred).numpy()

    results = {
        "n_cases": len(shared),
        "f1_micro": float(f1_score(gt_labels, pred_labels, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(gt_labels, pred_labels, average="macro", zero_division=0)),
        "classification_report": classification_report(
            gt_labels, pred_labels, target_names=PATHOLOGIES_LIST, digits=4, zero_division=0
        ),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True, help="Batch inference output directory")
    parser.add_argument("--gt-path", type=Path, required=True, help="CT-RATE GT JSON e.g. .../report_generation_valid.json")
    parser.add_argument("--radbert-path", type=Path, required=True, help="Path to RadBertClassifier.pth")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if not args.gt_path.exists():
        print(f"[eval-f1] ERROR: GT file not found: {args.gt_path}")
        raise SystemExit(1)
    if not args.radbert_path.exists():
        print(f"[eval-f1] ERROR: RadBertClassifier.pth not found: {args.radbert_path}")
        print("[eval-f1] Download with: DOWNLOAD_RADBERT=1 bash scripts/download_minimal_models.sh")
        raise SystemExit(1)

    results = compute_f1(
        output_dir=args.output_dir,
        gt_path=args.gt_path,
        split=args.split,
        radbert_path=args.radbert_path,
        batch_size=args.batch_size,
    )

    print("\n===== F1 Results =====")
    print(f"  cases   : {results['n_cases']}")
    print(f"  micro-F1: {results['f1_micro']:.4f}")
    print(f"  macro-F1: {results['f1_macro']:.4f}")
    print("\nPer-pathology:")
    print(results["classification_report"])

    out_file = args.output_dir / "f1_results.json"
    save = {k: v for k, v in results.items() if k != "classification_report"}
    save["classification_report_text"] = results["classification_report"]
    out_file.write_text(json.dumps(save, indent=2))
    print(f"[eval-f1] saved to {out_file}")


if __name__ == "__main__":
    main()
