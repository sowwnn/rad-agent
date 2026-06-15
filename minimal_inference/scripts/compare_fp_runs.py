"""Compare per-class predicted-positive (FP signal) counts between two verify-first runs.

Usage:
    python compare_fp_runs.py <OLD_run_dir> <NEW_run_dir>

Each run dir must contain a `trajectory/` folder of *.json trajectory files and a
`f1_results.json`. Prints per-class predicted-positive counts side by side plus the
micro/macro F1 delta. Use this — not the F1 number alone — to confirm a prompt change
moved FP in the intended direction without hurting the high-support classes.
"""
import json
import sys
from collections import Counter
from pathlib import Path


def predicted_positives(run_dir: Path) -> Counter:
    counts: Counter = Counter()
    for f in sorted((run_dir / "trajectory").glob("*.json")):
        traj = json.loads(f.read_text())
        meta = next((m for m in traj if m.get("role") == "meta"), None)
        if not meta:
            continue
        table = json.loads(meta["content"]).get("finding_table", [])
        for row in table:
            if row.get("status") == "positive":
                counts[row["canonical_label"]] += 1
    return counts


def f1(run_dir: Path) -> dict:
    return json.loads((run_dir / "f1_results.json").read_text())


def main() -> None:
    old_dir, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
    old_c, new_c = predicted_positives(old_dir), predicted_positives(new_dir)
    old_f1, new_f1 = f1(old_dir), f1(new_dir)

    labels = sorted(set(old_c) | set(new_c))
    print(f"{'Class':<36} {'OLD':>5} {'NEW':>5} {'Δ':>5}")
    print("-" * 54)
    for lbl in labels:
        o, n = old_c.get(lbl, 0), new_c.get(lbl, 0)
        flag = "  <-- " + ("FP DOWN" if n < o else "UP" if n > o else "") if o != n else ""
        print(f"{lbl:<36} {o:>5} {n:>5} {n - o:>+5}{flag}")

    print("-" * 54)
    print(f"micro F1: {old_f1['f1_micro']:.4f} -> {new_f1['f1_micro']:.4f} "
          f"({new_f1['f1_micro'] - old_f1['f1_micro']:+.4f})")
    print(f"macro F1: {old_f1['f1_macro']:.4f} -> {new_f1['f1_macro']:.4f} "
          f"({new_f1['f1_macro'] - old_f1['f1_macro']:+.4f})")


if __name__ == "__main__":
    main()
