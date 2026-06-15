"""
Warm the TotalSegmentator cache for a CT-RATE split BEFORE running the agent.

Why: during agent rollout the GPU is shared with CT-CLIP / CT-CHAT (single 24GB
card), so the heavyweight `pleural_pericard_effusion` task can OOM. Running it
here ahead of time — on a free GPU — writes the masks into PRECOMPUTED_SEG. When
the agent later calls the effusion / anatomy tools they find the files already
present and skip inference entirely (no GPU contention, no OOM).

This script calls the SAME tool functions the agent uses, on the SAME image
paths (resolved via load_ctrate_report_generation_scenarios), so the output
directory `PRECOMPUTED_SEG / Path(image_path).stem` matches exactly what the
runtime expects. No path logic is duplicated.

Run with the ctchat-tools-runtime python (has TotalSegmentator), with the same
RADAGENT_* env vars as test_batch.sh — see launch/precompute_segmentations.sh.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from radagent.constants_and_path_utils import PRECOMPUTED_SEG
from app.runtime.dataset_scenarios import load_ctrate_report_generation_scenarios
from tools.effusion_segmentation_tool import effusion_segmentation
from tools.anatomy_segmentation_tool import anatomy_segmentation, available_organs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--start-id", type=int, default=0)
    p.add_argument("--end-id", type=int, default=None,
                   help="inclusive; default = last case in split")
    p.add_argument("--device", default="gpu",
                   help="TotalSegmentator device: gpu | cpu | gpu:N (default gpu — "
                        "precompute runs offline on a free GPU)")
    p.add_argument("--skip-effusion", action="store_true")
    p.add_argument("--skip-anatomy", action="store_true")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel cases (default 1; use 2-3 when GPU has free VRAM)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    scenarios = load_ctrate_report_generation_scenarios(
        args.split, start_id=args.start_id, end_id=args.end_id
    )
    print(f"[precompute] split={args.split} "
          f"ids={args.start_id}-{args.end_id if args.end_id is not None else 'end'} "
          f"({len(scenarios)} case(s)) device={args.device}")
    print(f"[precompute] cache dir: {PRECOMPUTED_SEG}")

    failures: list[tuple[str, str, str]] = []  # (image_path, task, error)

    def process_case(idx_scenario):
        i, scenario = idx_scenario
        image_path = scenario["image_path"]
        out_dir = PRECOMPUTED_SEG / Path(image_path).stem
        tag = f"[{i + 1}/{len(scenarios)}] {Path(image_path).name}"
        case_failures = []

        if not Path(image_path).exists():
            print(f"{tag} WARNING: CT file not found at {image_path} — skipping")
            case_failures.append((image_path, "missing", "CT file not found"))
            return case_failures

        if not args.skip_effusion:
            t0 = time.time()
            try:
                effusion_segmentation(image_path, out_dir, device=args.device)
                print(f"{tag} effusion OK ({time.time() - t0:.0f}s)")
            except Exception as exc:  # noqa: BLE001
                print(f"{tag} effusion FAILED: {exc}")
                case_failures.append((image_path, "effusion", str(exc)))

        if not args.skip_anatomy:
            t0 = time.time()
            try:
                anatomy_segmentation(image_path, out_dir, available_organs,
                                     device=args.device)
                print(f"{tag} anatomy OK ({time.time() - t0:.0f}s)")
            except Exception as exc:  # noqa: BLE001
                print(f"{tag} anatomy FAILED: {exc}")
                case_failures.append((image_path, "anatomy", str(exc)))

        return case_failures

    # TotalSegmentator downloads use a fixed temp filename — run first case
    # sequentially to warm the model cache before parallel workers start.
    if args.workers > 1 and scenarios:
        failures.extend(process_case((0, scenarios[0])))
        remaining = list(enumerate(scenarios[1:], start=1))
    else:
        remaining = list(enumerate(scenarios))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_case, item): item[0] for item in remaining}
        for fut in as_completed(futs):
            failures.extend(fut.result())

    print(f"\n[precompute] done: {len(scenarios)} case(s), {len(failures)} failure(s)")
    for image_path, task, error in failures:
        print(f"  FAILED {task}: {Path(image_path).name} :: {error}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
