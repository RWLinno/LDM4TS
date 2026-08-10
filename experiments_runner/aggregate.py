#!/usr/bin/env python3
"""Aggregate experiment metrics into machine-readable + LaTeX tables (Phase 5).

Reads experiments_runner/runs/*/metrics.json, groups by (phase, dataset, horizon[, variant]),
computes mean/std over seeds, checks the MAE<=sqrt(MSE) invariant, and emits CSV/JSON/LaTeX.
No hand-copied numbers (master-prompt requirement).

Usage: python experiments_runner/aggregate.py [--phase p11]
"""
import argparse
import csv
import json
import os
import re
import statistics as st
from collections import defaultdict

RUNNER = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(RUNNER, "runs")
OUT = os.path.join(RUNNER, "aggregated")


def parse_id(exp_id):
    """p11_ETTh1_pl96_s1 -> (p11, ETTh1, 96, 1, ''); p12_ECL_pl96_p10_s2 -> variant p10;
    p03_ETTh1_vae_frozen_s1 -> variant vae_frozen."""
    m = re.match(r"(p\d+)_([A-Za-z0-9]+)_pl(\d+)(?:_(p\d+))?_s(\d+)$", exp_id)
    if m:
        return m.group(1), m.group(2), int(m.group(3)), int(m.group(5)), m.group(4) or ""
    m = re.match(r"(p\d+)_([A-Za-z0-9]+)_(vae_[a-z_]+|tc_[a-z_]+)_s(\d+)$", exp_id)
    if m:
        return m.group(1), m.group(2), 0, int(m.group(4)), m.group(3)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    groups = defaultdict(list)
    for d in sorted(os.listdir(RUNS)):
        mp = os.path.join(RUNS, d, "metrics.json")
        if not os.path.exists(mp):
            continue
        info = parse_id(d)
        if not info:
            continue
        phase, ds, pl, seed, variant = info
        if args.phase and phase != args.phase:
            continue
        try:
            m = json.load(open(mp))
        except Exception:
            continue
        if "mse" not in m or "mae" not in m:
            continue
        groups[(phase, ds, pl, variant)].append((seed, m["mse"], m["mae"]))

    rows = []
    for (phase, ds, pl, variant), vals in sorted(groups.items()):
        mses = [v[1] for v in vals]
        maes = [v[2] for v in vals]
        n = len(vals)
        row = {
            "phase": phase, "dataset": ds, "pred_len": pl, "variant": variant, "n_seeds": n,
            "mse_mean": round(st.mean(mses), 4),
            "mse_std": round(st.stdev(mses), 4) if n > 1 else 0.0,
            "mae_mean": round(st.mean(maes), 4),
            "mae_std": round(st.stdev(maes), 4) if n > 1 else 0.0,
            "seeds": sorted(v[0] for v in vals),
            "invariant_ok": all(mae <= mse ** 0.5 + 1e-9 for _, mse, mae in vals),
        }
        rows.append(row)

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2)
    if rows:
        with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)

    # LaTeX for the main (p11) table: dataset x horizon, mean+/-std
    p11 = [r for r in rows if r["phase"] == "p11"]
    if p11:
        by_ds = defaultdict(dict)
        for r in p11:
            by_ds[r["dataset"]][r["pred_len"]] = r
        horizons = sorted({r["pred_len"] for r in p11})
        lines = [r"\begin{tabular}{l" + "cc" * len(horizons) + "}", r"\toprule",
                 "Dataset & " + " & ".join(
                     [f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in horizons]) + r" \\",
                 " & " + " & ".join(["MSE & MAE"] * len(horizons)) + r" \\", r"\midrule"]
        for ds in sorted(by_ds):
            cells = []
            for h in horizons:
                r = by_ds[ds].get(h)
                if r:
                    cells.append(f"{r['mse_mean']:.3f}$\\pm${r['mse_std']:.3f}")
                    cells.append(f"{r['mae_mean']:.3f}$\\pm${r['mae_std']:.3f}")
                else:
                    cells += ["--", "--"]
            lines.append(f"{ds} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(OUT, "table_main_p11.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")

    bad = [r for r in rows if not r["invariant_ok"]]
    print(f"aggregated {len(rows)} groups from {sum(r['n_seeds'] for r in rows)} runs -> {OUT}")
    print(f"invariant violations: {len(bad)}")
    for r in bad:
        print("  VIOLATION", r["phase"], r["dataset"], r["pred_len"], r["variant"])


if __name__ == "__main__":
    main()
