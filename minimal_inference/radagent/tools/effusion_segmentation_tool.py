# -*- coding: utf-8 -*-
import os
import glob
from pathlib import Path
import subprocess


def run_totalsegmentator(ct_path, out_dir, task, roi_subset=None, device="cpu"):
    # Run as a subprocess (clean process, no inherited CUDA/threads) and force
    # SERIAL saving with -ns 1. TotalSegmentator's parallel save path forks a
    # multiprocessing Pool (nnunet.py) from a process that has CUDA + PyTorch/OpenMP
    # threads already running; the forked workers inherit locked mutexes and the
    # "Saving segmentations" step deadlocks on the larger 1024^3 cases. -ns 1 takes
    # the no-pool serial branch: slower to save but cannot deadlock.
    n_save = int(os.environ.get("TS_THR_SAVING", 1))
    n_resamp = int(os.environ.get("TS_THR_RESAMP", 1))
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        "TotalSegmentator",
        "-i", str(ct_path),
        "-o", str(out_dir),
        "--device", device,
        "-ta", task,
        "-nr", str(n_resamp),
        "-ns", str(n_save),
    ]
    if roi_subset:
        cmd += ["--roi_subset"] + list(roi_subset)
    print(">>> running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(">>> TotalSegmentator finished, result stored in:", out_dir)


def effusion_segmentation(ct_path, out_dir, device="cpu"):
    out_dir = Path(out_dir)
    target_paths = [
        out_dir / "pleural_effusion.nii.gz",
        out_dir / "pericardial_effusion.nii.gz",
    ]
    if not all([p.exists() for p in target_paths]):
        run_totalsegmentator(ct_path, out_dir, task="pleural_pericard_effusion", device=device)
        print(glob.glob(str(out_dir / "*.nii.gz")))
    return f"List of saved segmentation files: {[str(p) for p in target_paths]}"


if __name__ == "__main__":
    from fastmcp import FastMCP
    from tool_configs import args_tools
    from constants_and_path_utils import PRECOMPUTED_SEG

    args = args_tools()

    mcp = FastMCP("see", stateless_http=False)

    @mcp.tool()
    async def effusion_segmentation_tool(image_path: str) -> dict:
        """Generates pleural and pericardial effusion segmentations maps."""
        out_dir = PRECOMPUTED_SEG / Path(image_path).stem
        result = effusion_segmentation(image_path, out_dir)
        return {"meta": image_path, "outputs": result}

    mcp.run(transport="http", host=args.host, port=args.port)
