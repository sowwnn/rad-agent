#!/usr/bin/env python
"""CT-Chat-only baseline: generate a report per case with the bare CT-Chat model
(no orchestrator, no classifier, no slice_vqa, no gate/critic) and write the
output in the trajectory format expected by eval_f1.py.

Run inside the tool_box container (same as precompute), e.g.:
    cd /workspace/minimal_inference
    python scripts/ctchat_only_report.py --start-id 0 --end-id 18 \
        --out-dir /data/local_data/outputs/ctchat_only/val_19cases
"""
import argparse
import json
import sys
from pathlib import Path

# Same prompt the agent passes to report_generation_tool.
QUERY = "Generate a radiology report for this chest CT scan."
SUFFIX = "<report_generation>"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--start-id", type=int, default=0)
    ap.add_argument("--end-id", type=int, default=18)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--debug",
        action="store_true",
        help="Replay the exact per-cluster ct_vqa_tool query the arbitration sends and "
        "print RAW + parsed output to diagnose empty/leak/crash. No files written.",
    )
    args = ap.parse_args()

    # Imports deferred so --help works without the heavy deps.
    from app.runtime.dataset_scenarios import load_ctrate_report_generation_scenarios
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "radagent" / "toolbox_src" / "CT_CHAT_main"))
    from ct_chat_full_model import CTChat_full_model

    scenarios = load_ctrate_report_generation_scenarios(
        split=args.split, start_id=args.start_id, end_id=args.end_id
    )
    print(f"[ctchat-only] {len(scenarios)} cases ({args.start_id}-{args.end_id})", flush=True)

    if args.debug:
        _run_debug(scenarios, CTChat_full_model(device=args.device))
        return

    if args.out_dir is None:
        ap.error("--out-dir is required unless --debug is set")
    traj_dir = args.out_dir / "trajectory"
    traj_dir.mkdir(parents=True, exist_ok=True)

    model = CTChat_full_model(device=args.device)

    for sc in scenarios:
        image_path = str(sc["image_path"])
        stem = Path(image_path).name.split(".nii")[0]
        out_file = traj_dir / f"{stem}_trajectory.json"
        if out_file.exists():
            print(f"[ctchat-only] skip {stem} (exists)", flush=True)
            continue
        formatted = f"<image>\n<provided>{QUERY}{SUFFIX}"
        report = model.run_batch([formatted], [image_path])[0]
        assistant = {"role": "assistant",
                     "content": json.dumps({"action": "final_answer", "answer": report})}
        out_file.write_text(json.dumps([assistant], indent=2))
        print(f"[ctchat-only] {stem}: {len(report)} chars", flush=True)

    print("[ctchat-only] done", flush=True)


# ct_vqa_tool (the call arbitration actually makes) wraps queries with this suffix.
VQA_SUFFIX = "<long_answer>"


def _looks_like_leak(text: str) -> bool:
    return "You are CT-CHAT" in text


def _run_debug(scenarios, model) -> None:
    """For each case x cluster: send the real per-cluster prompt and print RAW output."""
    from app.runtime.clusters import CLUSTER_DEFS, get_prompt, parse_cluster_response

    for sc in scenarios:
        image_path = str(sc["image_path"])
        stem = Path(image_path).name.split(".nii")[0]
        for cluster_id in CLUSTER_DEFS:
            prompt = get_prompt(cluster_id)
            formatted = f"<image>\n<provided>{prompt}{VQA_SUFFIX}"
            raw = model.run_batch([formatted], [image_path])[0]
            parsed = parse_cluster_response(cluster_id, raw)
            flags = []
            if not raw.strip() or raw.strip() == ".":
                flags.append("EMPTY")
            if _looks_like_leak(raw):
                flags.append("PROMPT-LEAK")
            if not parsed:
                flags.append("PARSE-EMPTY")
            status = ",".join(flags) if flags else "OK"
            print(f"\n===== {stem} / {cluster_id} [{status}] =====", flush=True)
            print(f"--- RAW ({len(raw)} chars) ---\n{raw[:1500]}", flush=True)
            print(f"--- PARSED ---\n{parsed}", flush=True)
    print("\n[ctchat-debug] done", flush=True)


if __name__ == "__main__":
    main()
