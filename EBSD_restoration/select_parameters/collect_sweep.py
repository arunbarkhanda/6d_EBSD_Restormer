#!/usr/bin/env python3
"""
Rank sweep runs by their best validation deg_all (read from each run's metrics.json).
Lower is better; the top row is the best (lambda1, lambda2).

Examples (from the repo root):
    python select_hyperparameters/collect_sweep.py                        # runs/sweep
    python select_hyperparameters/collect_sweep.py --root runs/seedsweep  # seed sweep
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/sweep",
    # ap.add_argument("--root", default="runs/seedsweep",
                    help="folder containing the per-config run subfolders")
    args = ap.parse_args()

    rows = []
    for mp in glob.glob(os.path.join(args.root, "*", "metrics.json")):
        try:
            with open(mp) as f:
                rows.append(json.load(f))
        except (OSError, json.JSONDecodeError) as e:
            print(f"skip {mp}: {e}")

    if not rows:
        print(f"No metrics.json found under {args.root}")
        return

    rows.sort(key=lambda m: m.get("best_deg_all", float("inf")))
    hdr = f"{'deg_all':>8} {'deg_miss':>9} {'lambda1':>8} {'lambda2':>8} {'epoch':>6} {'src':>4}  out_dir"
    print(hdr)
    print("-" * len(hdr))
    for m in rows:
        print(
            f"{m.get('best_deg_all', float('nan')):8.3f} "
            f"{m.get('deg_miss_at_best_deg_all', float('nan')):9.3f} "
            f"{str(m.get('lambda1')):>8} {str(m.get('lambda2')):>8} "
            f"{m.get('best_deg_all_epoch', -1):6d} "
            f"{m.get('metrics_source', '?'):>4}  {m.get('out_dir', '')}"
        )


if __name__ == "__main__":
    main()
