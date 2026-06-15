"""Batch inference CLI for the verify-first pipeline (v1stRad §12).

Replaces minimal_ct_agent_batch.py with the static-routing, 5-call pipeline.

Usage (inside tool_box container or ctchat-tools-runtime conda env):

    python -m app.cli.verify_first_batch \\
        --split val \\
        --start-id 0 --end-id 20 \\
        --toolbox-url http://127.0.0.1:8080/mcp \\
        --output-dir /data/outputs/vfr_val_run1

Output structure (same as old batch runner for eval_f1.py compatibility):
    <output-dir>/
        trajectory/<scan_id>_trajectory.json   # report + table + trace
        fails/<scan_id>_trajectory.json        # on error
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from app.runtime.verify_first_runtime import VerifyFirstResult, run_verify_first
from radagent.constants_and_path_utils import OUTPUTS


# ── Dataset loading (reuse existing helper) ────────────────────────────────────────

def load_scenarios(split: str, start_id: int, end_id: int | None) -> list[dict[str, Any]]:
    from app.runtime.dataset_scenarios import load_ctrate_report_generation_scenarios
    return load_ctrate_report_generation_scenarios(split, start_id=start_id, end_id=end_id)


# ── Output format (eval_f1.py expects a JSON with a "final_answer" message) ───────

def _to_trajectory_payload(
    result: VerifyFirstResult,
    scenario: dict[str, Any],
) -> list[dict[str, Any]]:
    """Produce a trajectory JSON compatible with eval_f1.py's extract_report logic.

    eval_f1.py looks for the last message with ``action == "final_answer"`` and reads
    its ``answer`` field as the generated report text.
    """
    table_data = json.loads(result.table.to_json())
    return [
        {
            "role": "assistant",
            "content": json.dumps({
                "action": "final_answer",
                "answer": result.report,
                "reasoning": "verify-first pipeline",
                "preliminary_findings": result.table.as_text_summary(),
            }, ensure_ascii=False),
        },
        {
            "role": "meta",
            "content": json.dumps({
                "pipeline": "verify-first-v1",
                "finding_table": table_data,
                "extra_draft": result.extra_draft,
                "trace_problems": result.trace_problems,
                "status": "success",
                "task_id": scenario["task_id"],
                "image_path": scenario["image_path"],
            }, ensure_ascii=False),
        },
    ]


def _to_failure_payload(
    error: str,
    scenario: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        {
            "role": "meta",
            "content": json.dumps({
                "status": "failed",
                "error": error,
                "task_id": scenario["task_id"],
                "image_path": scenario["image_path"],
            }, ensure_ascii=False),
        }
    ]


# ── File helpers ──────────────────────────────────────────────────────────────────

def _trace_filename(scenario: dict[str, Any]) -> str:
    stem = Path(str(scenario["image_path"]).replace(".nii", "").replace(".gz", "")).name
    return f"{stem}_trajectory{scenario['task_id']}.json"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


# ── Single case ───────────────────────────────────────────────────────────────────

async def run_single_case(
    scenario: dict[str, Any],
    *,
    output_dir: Path,
    toolbox_url: str,
) -> dict[str, Any]:
    traj_path = output_dir / "trajectory" / _trace_filename(scenario)
    fail_path = output_dir / "fails" / _trace_filename(scenario)

    if traj_path.exists():
        if fail_path.exists():
            fail_path.unlink()
        return {"task_id": scenario["task_id"], "status": "skipped", "path": traj_path}

    ct_path = scenario["image_path"]
    try:
        result = await run_verify_first(ct_path, toolbox_url=toolbox_url)
        if fail_path.exists():
            fail_path.unlink()
        _write_json(traj_path, _to_trajectory_payload(result, scenario))
        return {"task_id": scenario["task_id"], "status": "success", "path": traj_path}
    except Exception as exc:
        _write_json(fail_path, _to_failure_payload(str(exc), scenario))
        return {"task_id": scenario["task_id"], "status": "failed", "error": str(exc), "path": fail_path}


# ── Batch ─────────────────────────────────────────────────────────────────────────

async def run_batch(
    scenarios: list[dict[str, Any]],
    *,
    output_dir: Path,
    toolbox_url: str,
    max_concurrent: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "trajectory").mkdir(exist_ok=True)
    (output_dir / "fails").mkdir(exist_ok=True)

    semaphore = asyncio.Semaphore(max_concurrent)

    async def bounded(scenario: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            return await run_single_case(scenario, output_dir=output_dir, toolbox_url=toolbox_url)

    tasks = [asyncio.create_task(bounded(s)) for s in scenarios]
    succeeded = failed = skipped = 0
    for fut in asyncio.as_completed(tasks):
        res = await fut
        if res["status"] == "success":
            succeeded += 1
            print(f"[vfr-batch] ✓ {res['task_id']} → {res['path']}", flush=True)
        elif res["status"] == "skipped":
            skipped += 1
            print(f"[vfr-batch] - {res['task_id']} (already done)", flush=True)
        else:
            failed += 1
            print(f"[vfr-batch] ✗ {res['task_id']}: {res.get('error', '')}", flush=True)

    print(
        f"[vfr-batch] done — success={succeeded} skipped={skipped} failed={failed} "
        f"total={len(scenarios)}",
        flush=True,
    )


# ── Entry point ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify-first batch inference")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--end-id", type=int, default=None)
    parser.add_argument("--toolbox-url", default="http://127.0.0.1:8080/mcp")
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or (
        OUTPUTS / "ctrate_report_generation" / "verify_first" / f"{args.split}_{ts}"
    )
    print(f"[vfr-batch] output: {output_dir}", flush=True)

    scenarios = load_scenarios(args.split, args.start_id, args.end_id)
    print(f"[vfr-batch] {len(scenarios)} scenario(s) loaded", flush=True)

    asyncio.run(
        run_batch(
            scenarios,
            output_dir=output_dir,
            toolbox_url=args.toolbox_url,
            max_concurrent=args.max_concurrent,
        )
    )


if __name__ == "__main__":
    main()
