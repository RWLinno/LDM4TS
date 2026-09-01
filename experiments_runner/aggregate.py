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
    p03_ETTh1_vae_frozen_s1 -> variant vae_frozen;
    p16_ETTh1_iTransformer_pl96_s1 -> variant = model name (baseline)."""
    m = re.match(r"(p16)_([A-Za-z0-9]+)_([A-Za-z0-9+]+)_pl(\d+)_s(\d+)$", exp_id)
    if m:
        return m.group(1), m.group(2), int(m.group(4)), int(m.group(5)), m.group(3)
    # P1.9 lookback study: p19_ETTh1_sl336_pl96_s1 -> variant "sl336"
    m = re.match(r"(p19)_([A-Za-z0-9]+)_sl(\d+)_pl(\d+)_s(\d+)$", exp_id)
    if m:
        return m.group(1), m.group(2), int(m.group(4)), int(m.group(5)), "sl" + m.group(3)
    # P1.3 view selection / P1.4 gate+fusion operator: variant may contain underscores
    m = re.match(r"(p13|p14)_([A-Za-z0-9]+)_([A-Za-z][A-Za-z0-9_]*)_pl(\d+)_s(\d+)$", exp_id)
    if m:
        return m.group(1), m.group(2), int(m.group(4)), int(m.group(5)), m.group(3)
    m = re.match(r"(p\d+b?)_([A-Za-z0-9]+)_pl(\d+)(?:_(p\d+))?_s(\d+)$", exp_id)
    if m:
        return m.group(1), m.group(2), int(m.group(3)), int(m.group(5)), m.group(4) or ""
    m = re.match(r"(p\d+)_([A-Za-z0-9]+)_(vae_[a-z_]+|tc_[a-z_]+)_s(\d+)$", exp_id)
    if m:
        return m.group(1), m.group(2), 0, int(m.group(4)), m.group(3)
    return None


# Runs whose visual encoding silently degraded: GAF and/or RP construction hit CUDA OOM and fell
# back to the segmentation view, so these are effectively view-ablated runs and must not be
# aggregated into a `full`-model cell (audit A4). Verified with
#   grep -c "Falling back" experiments_runner/runs/<id>/stdout.log
DEGRADED_RUNS = {
    "p11_Traffic_pl192_s1": "ours: 1093 GAF/RP fallbacks to SEG (682 gaf, 411 rp)",
    "p11_Traffic_pl96_s1": "ours: 106 GAF fallbacks to SEG",
    "p11_Traffic_pl96_s3": "ours: 106 GAF fallbacks to SEG",
    # Same rule applied to a baseline (audit A8): this run diverged rather than merely
    # underperforming -- train loss fell 0.639 -> 0.285 while validation rose 1.667 -> 1.943 and
    # test rose 0.546 -> 1.473, so early stopping retained a bad checkpoint. Reporting it as
    # TimesNet's capability would overstate our own margin; excluded and footnoted instead.
    "p16_ETTh1_TimesNet_pl720_s1": "baseline: diverged (train down, vali/test up monotonically; "
                                   "epoch-1 test loss 0.546 vs reported 0.997)",
}


def p11s_facts(rows, groups):
    """Machine-derived facts for the genuine multi-seed phase (audit A1).

    Includes a per-cell seed-paired comparison against p11 where both exist. The pairing is by
    SEED INDEX, which is only meaningful now that --seed actually controls the run; on the p11
    data alone such a test would have been invalid, which is why none was ever claimed.
    Reported as a paired mean difference with its own std -- not as a p-value, because 3 pairs
    per cell is far too few to support one.
    """
    sel = [r for r in rows if r["phase"] == "p11s"]
    if not sel:
        return None
    stds = [r["mse_std"] for r in sel if r["n_seeds"] > 1]
    rel = [100.0 * r["mse_std"] / r["mse_mean"] for r in sel if r["n_seeds"] > 1
           and r["mse_mean"]]
    out = {
        "n_runs": sum(r["n_seeds"] for r in sel),
        "n_cells": len(sel),
        "n_cells_with_3_seeds": sum(1 for r in sel if r["n_seeds"] == 3),
        "n_cells_std_exactly_zero": sum(1 for r in sel if r["n_seeds"] > 1
                                        and r["mse_std"] == 0.0),
        "mse_std_min": round(min(stds), 6) if stds else None,
        "mse_std_max": round(max(stds), 6) if stds else None,
        "mse_std_mean": round(st.mean(stds), 6) if stds else None,
        "mse_rel_std_pct_mean": round(st.mean(rel), 4) if rel else None,
        "mse_rel_std_pct_max": round(max(rel), 4) if rel else None,
        "note": "std is over REAL random seeds (1,2,3): --seed now seeds random/numpy/torch/CUDA "
                "before any model or dataloader is built. Contrast p11, whose spread is "
                "run-to-run non-determinism of one identical configuration (audit A1).",
    }
    paired = []
    for r in sel:
        old = {s: (m, a) for s, m, a in groups.get(("p11", r["dataset"], r["pred_len"], ""), [])}
        new = {s: (m, a) for s, m, a in groups.get(("p11s", r["dataset"], r["pred_len"], ""), [])}
        shared = sorted(set(old) & set(new))
        if len(shared) < 2:
            continue
        d = [new[s][0] - old[s][0] for s in shared]
        paired.append({
            "dataset": r["dataset"], "H": r["pred_len"], "n_pairs": len(shared),
            "seeds": shared,
            "p11_mse_mean": round(st.mean([old[s][0] for s in shared]), 5),
            "p11s_mse_mean": round(st.mean([new[s][0] for s in shared]), 5),
            "paired_mean_diff": round(st.mean(d), 5),
            "paired_std_diff": round(st.stdev(d), 5) if len(d) > 1 else 0.0,
            "pct_change": round(100.0 * st.mean(d) / st.mean([old[s][0] for s in shared]), 3),
        })
    out["paired_vs_p11"] = paired
    if paired:
        out["paired_vs_p11_summary"] = {
            "n_cells": len(paired),
            "p11s_better": sum(1 for p in paired if p["paired_mean_diff"] < 0),
            "p11s_worse": sum(1 for p in paired if p["paired_mean_diff"] > 0),
            "mean_pct_change": round(st.mean([p["pct_change"] for p in paired]), 3),
            "caveat": "p11s differs from p11 in TWO ways at once (real seeds AND the O1 "
                      "periodicity), so a difference cannot be attributed to either alone.",
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default=None)
    ap.add_argument("--include-degraded", action="store_true",
                    help="aggregate the OOM-degraded runs too (default: exclude, see A4)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    groups = defaultdict(list)
    excluded = []
    for d in sorted(os.listdir(RUNS)):
        mp = os.path.join(RUNS, d, "metrics.json")
        if not os.path.exists(mp):
            continue
        info = parse_id(d)
        if not info:
            continue
        if d in DEGRADED_RUNS and not args.include_degraded:
            excluded.append({"run": d, "reason": DEGRADED_RUNS[d]})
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

    # ---- p11s: the genuine multi-seed main table (audit A1 closed).
    # Kept as its OWN table rather than merged into p11: p11's replicates are three runs of one
    # identical configuration, p11s's are real seeds, and p11s additionally carries the O1
    # periodicity. Averaging the two would mix configurations and mislabel the spread.
    p11s = [r for r in rows if r["phase"] == "p11s"]
    if p11s:
        by_ds = defaultdict(dict)
        for r in p11s:
            by_ds[r["dataset"]][r["pred_len"]] = r
        horizons = sorted({r["pred_len"] for r in p11s})
        lines = [r"\begin{tabular}{l" + "cc" * len(horizons) + "}", r"\toprule",
                 "Dataset & " + " & ".join(
                     [f"\\multicolumn{{2}}{{c}}{{$H={h}$}}" for h in horizons]) + r" \\",
                 " & " + " & ".join(["MSE & MAE"] * len(horizons)) + r" \\", r"\midrule"]
        for ds in sorted(by_ds):
            cells = []
            for h in horizons:
                r = by_ds[ds].get(h)
                if not r:
                    cells += ["--", "--"]
                elif r["n_seeds"] < 3:
                    # Fewer than the designed 3 seeds: mark it rather than let a reader assume
                    # the full replication.
                    cells += [f"{r['mse_mean']:.3f}$^\\dagger$", f"{r['mae_mean']:.3f}$^\\dagger$"]
                else:
                    cells += [f"{r['mse_mean']:.3f}$\\pm${r['mse_std']:.3f}",
                              f"{r['mae_mean']:.3f}$\\pm${r['mae_std']:.3f}"]
            lines.append(f"{ds} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(OUT, "table_main_p11s.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")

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
        marked = []
        for ds in sorted(by_ds):
            cells = []
            for h in horizons:
                r = by_ds[ds].get(h)
                if r:
                    # A single remaining run carries no spread; printing "+/-0.000" would
                    # overstate the evidence, so such cells are daggered instead.
                    if r["n_seeds"] < 2:
                        cells.append(f"{r['mse_mean']:.3f}$^\\dagger$")
                        cells.append(f"{r['mae_mean']:.3f}$^\\dagger$")
                        marked.append(f"{ds}/{h}")
                    else:
                        cells.append(f"{r['mse_mean']:.3f}$\\pm${r['mse_std']:.3f}")
                        cells.append(f"{r['mae_mean']:.3f}$\\pm${r['mae_std']:.3f}")
                else:
                    cells += ["--", "--"]
            lines.append(f"{ds} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(OUT, "table_main_p11.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")

    # LaTeX baseline comparison (p16 baselines vs our p11 LDM4TS), same protocol (R7.10/R5.2)
    p16 = [r for r in rows if r["phase"] == "p16"]
    if p16:
        ours = {(r["dataset"], r["pred_len"]): r for r in rows if r["phase"] == "p11"}
        models = sorted({r["variant"] for r in p16})
        datasets = sorted({r["dataset"] for r in p16})
        horizons = sorted({r["pred_len"] for r in p16})
        lines = [r"\begin{tabular}{ll" + "cc" * len(horizons) + "}", r"\toprule",
                 "Dataset & Model & " + " & ".join(
                     [f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in horizons]) + r" \\",
                 " & & " + " & ".join(["MSE & MAE"] * len(horizons)) + r" \\", r"\midrule"]
        for ds in datasets:
            for mdl in ["LDM4TS (ours)"] + models:
                cells = []
                for h in horizons:
                    if mdl == "LDM4TS (ours)":
                        r = ours.get((ds, h))
                    else:
                        r = next((x for x in p16 if x["dataset"] == ds and x["pred_len"] == h
                                  and x["variant"] == mdl), None)
                    if r:
                        cells += [f"{r['mse_mean']:.3f}", f"{r['mae_mean']:.3f}"]
                    else:
                        # Distinguish "excluded because the run diverged" from "no run".
                        exc = any(e["run"].startswith(f"p16_{ds}_{mdl}_pl{h}")
                                  for e in excluded)
                        cells += ([r"$\ddagger$", r"$\ddagger$"] if exc else ["--", "--"])
                lines.append(f"{ds} & {mdl} & " + " & ".join(cells) + r" \\")
            lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(OUT, "table_baselines_p16.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")

    def pretty(v):
        """LaTeX-safe, human-readable variant label."""
        m = {"vae_frozen": "frozen VAE", "vae_trainable": "fine-tuned VAE",
             "vae_ts_ae": "TS autoencoder", "vae_direct": "no VAE (direct)",
             "tc_bert": "LM prompt", "tc_numeric_text": "numeric-only prompt",
             "tc_numeric_mlp": "numeric MLP", "tc_none": "no TC",
             "p10": "10\\%", "p5": "5\\%",
             "full": "all three views (SEG+GAF+RP)", "without_seg": "w/o SEG",
             "without_gaf": "w/o GAF", "without_rp": "w/o RP",
             "simple_add": "unweighted sum (no gate)", "without_TE": "visual branch only",
             "without_VE": "temporal branch only"}
        return m.get(v, str(v).replace("_", "\\_"))

    def simple_table(phase, fname, caption_cols=("MSE", "MAE"), variant_label="variant"):
        sel = [r for r in rows if r["phase"] == phase]
        if not sel:
            return
        horizons = sorted({r["pred_len"] for r in sel})
        variants = sorted({r["variant"] for r in sel})
        # p03/p04 encode the variant in the id and carry no horizon; label the column properly.
        hdr = ([f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in horizons] if horizons != [0]
               else [r"\multicolumn{2}{c}{pred.\ 96}"])
        lines = [r"\begin{tabular}{ll" + "cc" * len(horizons) + "}", r"\toprule",
                 f"Dataset & {variant_label} & " + " & ".join(hdr) + r" \\",
                 " & & " + " & ".join([" & ".join(caption_cols)] * len(horizons)) + r" \\",
                 r"\midrule"]
        for ds in sorted({r["dataset"] for r in sel}):
            for var in variants:
                cells = []
                for h in horizons:
                    r = next((x for x in sel if x["dataset"] == ds and x["pred_len"] == h
                              and x["variant"] == var), None)
                    if not r:
                        cells += ["--", "--"]
                    elif r["n_seeds"] > 1:
                        cells += [f"{r['mse_mean']:.3f}$\\pm${r['mse_std']:.3f}",
                                  f"{r['mae_mean']:.3f}$\\pm${r['mae_std']:.3f}"]
                    else:
                        cells += [f"{r['mse_mean']:.3f}", f"{r['mae_mean']:.3f}"]
                if any(c != "--" for c in cells):
                    lines.append(f"{ds} & {pretty(var) if var else '-'} & "
                                 + " & ".join(cells) + r" \\")
            lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(OUT, fname), "w") as f:
            f.write("\n".join(lines) + "\n")

    simple_table("p12", "table_fewshot_p12.tex", variant_label="fraction")
    simple_table("p03", "table_vae_p03.tex", variant_label="VAE mode")
    simple_table("p04", "table_tc_p04.tex", variant_label="TC mode")

    # Reconstruction-error table (R1.2/R5.1/R7.5), from vae_reconstruction.py.
    recon_path = os.path.join(OUT, "vae_reconstruction.json")
    if os.path.exists(recon_path):
        rec = json.load(open(recon_path))
        rr = rec["rows"]
        label = {"vae": r"frozen SD-VAE (as deployed)",
                 "resample": r"bilinear resample (same compression)",
                 "mean": r"per-view mean (trivial)",
                 "small_ae": r"small conv AE, trained \emph{on} reconstruction"}
        view_lbl = {"seg": "SEG", "gaf": "GAF", "rp": "RP"}
        datasets = sorted({r["dataset"] for r in rr})
        lines = [r"\begin{tabular}{ll" + "cccc" * len(datasets) + "}", r"\toprule",
                 "View & Method & " + " & ".join(
                     [f"\\multicolumn{{4}}{{c}}{{{d}}}" for d in datasets]) + r" \\",
                 " & & " + " & ".join(
                     [r"MSE & MAE & EV & SSIM"] * len(datasets)) + r" \\", r"\midrule"]
        for view in ("seg", "gaf", "rp"):
            for meth in ("vae", "small_ae", "resample", "mean"):
                cells = []
                for d in datasets:
                    r = next((x for x in rr if x["dataset"] == d and x["view"] == view
                              and x["method"] == meth), None)
                    if not r:
                        cells += ["--"] * 4
                        continue
                    cells += [f"{r['mse']:.4f}", f"{r['mae']:.4f}",
                              f"{r['explained_variance']:.3f}", f"{r['ssim']:.3f}"]
                lines.append(f"{view_lbl[view]} & {label[meth]} & " + " & ".join(cells) + r" \\")
            lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(OUT, "table_vae_recon.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")
        facts_recon = {}
        for r in rr:
            facts_recon[f"{r['dataset']}/{r['view']}/{r['method']}"] = {
                "mse": round(r["mse"], 5), "mae": round(r["mae"], 5),
                "explained_variance": round(r["explained_variance"], 4),
                "ssim": round(r["ssim"], 4), "n_windows": r["n_windows"]}

    def delta_table(phase, fname, order, variant_label, ref="full", labels=None):
        """Variant-vs-reference table with a relative-MSE column, plus a pending-cell report.

        Cells with no completed run print as '--' (still running); the caller is expected to
        state that explicitly in the manuscript.
        """
        sel = [r for r in rows if r["phase"] == phase]
        if not sel:
            return []
        horizons = sorted({r["pred_len"] for r in sel})
        datasets = sorted({r["dataset"] for r in sel})
        variants = [v for v in order if any(r["variant"] == v for r in sel)]
        variants += sorted({r["variant"] for r in sel} - set(variants))
        get = lambda ds, h, v: next((x for x in sel if x["dataset"] == ds
                                     and x["pred_len"] == h and x["variant"] == v), None)
        lines = [r"\begin{tabular}{ll" + "ccc" * len(horizons) + "}", r"\toprule",
                 f"Dataset & {variant_label} & " + " & ".join(
                     [f"\\multicolumn{{3}}{{c}}{{$H={h}$}}" for h in horizons]) + r" \\",
                 " & & " + " & ".join([r"MSE & MAE & $\Delta$MSE"] * len(horizons)) + r" \\",
                 r"\midrule"]
        pending = []
        for ds in datasets:
            for v in variants:
                cells = []
                for h in horizons:
                    r, r0 = get(ds, h, v), get(ds, h, ref)
                    if not r:
                        cells += ["--", "--", "--"]
                        pending.append(f"{phase}/{ds}/{v}/H{h}")
                        continue
                    # Only print a spread when more than one run backs the cell.
                    if r["n_seeds"] > 1:
                        cells.append(f"{r['mse_mean']:.3f}$\\pm${r['mse_std']:.3f}")
                        cells.append(f"{r['mae_mean']:.3f}$\\pm${r['mae_std']:.3f}")
                    else:
                        cells.append(f"{r['mse_mean']:.3f}")
                        cells.append(f"{r['mae_mean']:.3f}")
                    if v == ref or not r0:
                        cells.append("--")
                    else:
                        d = 100.0 * (r["mse_mean"] - r0["mse_mean"]) / r0["mse_mean"]
                        cells.append(f"{d:+.1f}\\%")
                label = (labels or {}).get(v) or pretty(v)
                lines.append(f"{ds} & {label} & " + " & ".join(cells) + r" \\")
            lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(OUT, fname), "w") as f:
            f.write("\n".join(lines) + "\n")
        return pending

    # Queue-vs-evidence reconciliation: any queued exp_id with no metrics.json is still pending.
    # Reported explicitly so the manuscript can mark incomplete cells instead of hiding them.
    pending_cells = []

    def _has_mse(d):
        """A run counts as complete only if its metrics.json actually carries an MSE.

        Some directories hold a partial metrics.json (parameter counts written at model build
        time, metrics not yet written). Keying on file existence alone would silently report
        those as finished (audit A14).
        """
        p = os.path.join(RUNS, d, "metrics.json")
        if not os.path.exists(p):
            return False
        try:
            return "mse" in json.load(open(p))
        except Exception:
            return False

    have = {d for d in os.listdir(RUNS) if _has_mse(d)}
    for q in sorted(os.listdir(RUNNER)):
        if not (q.startswith("queue_") and q.endswith(".jsonl")):
            continue
        for line in open(os.path.join(RUNNER, q)):
            line = line.strip()
            if not line:
                continue
            try:
                eid = json.loads(line).get("exp_id", "")
            except Exception:
                continue
            if eid and eid not in have and eid not in pending_cells:
                pending_cells.append(eid)

    delta_table(
        "p13", "table_views_p13.tex",
        ["full", "without_seg", "without_gaf", "without_rp"], "view set")
    delta_table(
        "p14", "table_fusion_p14.tex",
        ["full", "simple_add", "without_VE", "without_TE"], "fusion operator",
        labels={"full": "gated fusion (ours)"})

    # P1.9 lookback study: rows are lookback lengths, delta relative to the 96 default
    p19 = [r for r in rows if r["phase"] == "p19"]
    if p19:
        datasets = sorted({r["dataset"] for r in p19})
        lbs = sorted({int(r["variant"][2:]) for r in p19})
        lines = [r"\begin{tabular}{l" + "ccc" * len(datasets) + "}", r"\toprule",
                 "Lookback $L$ & " + " & ".join(
                     [f"\\multicolumn{{3}}{{c}}{{{ds}}}" for ds in datasets]) + r" \\",
                 " & " + " & ".join([r"MSE & MAE & $\Delta$MSE"] * len(datasets)) + r" \\",
                 r"\midrule"]
        base = {ds: next((r for r in p19 if r["dataset"] == ds and r["variant"] == "sl96"), None)
                for ds in datasets}
        for L in lbs:
            cells = []
            for ds in datasets:
                r = next((x for x in p19 if x["dataset"] == ds
                          and x["variant"] == f"sl{L}"), None)
                if not r:
                    cells += ["--", "--", "--"]
                    continue
                cells.append(f"{r['mse_mean']:.3f}")
                cells.append(f"{r['mae_mean']:.3f}")
                b = base.get(ds)
                cells.append("--" if (not b or L == 96) else
                             f"{100.0 * (r['mse_mean'] - b['mse_mean']) / b['mse_mean']:+.1f}\\%")
            lines.append(f"{L} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(OUT, "table_lookback_p19.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")

    # Probabilistic table: p15 (sampling) vs p15b (quantile head) with calibration columns
    prob = [r for r in rows if r["phase"] in ("p15", "p15b")]
    if prob:
        det = {}
        for d in sorted(os.listdir(RUNS)):
            mp = os.path.join(RUNS, d, "metrics.json")
            info = parse_id(d)
            if not os.path.exists(mp) or not info or info[0] not in ("p15", "p15b"):
                continue
            m = json.load(open(mp))
            det.setdefault((info[0], info[1], info[2]), []).append(m)
        lines = [r"\begin{tabular}{llccccc}", r"\toprule",
                 r"Dataset & Horizon & Method & MSE & CRPS/QICE & PICP@90 & MPIW@90 \\", r"\midrule"]
        for (ph, ds, pl), ms in sorted(det.items()):
            n = len(ms)
            def avg(k):
                v = [m[k] for m in ms if k in m]
                return st.mean(v) if v else float("nan")
            name = "sampling" if ph == "p15" else "quantile head (ours, new)"
            picp = avg("picp_90") if ph == "p15" else avg("q_picp_90")
            mpiw = avg("mpiw_90") if ph == "p15" else avg("q_mpiw_90")
            cq = (f"{avg('crps'):.3f}/{avg('qice'):.3f}" if ph == "p15" else "--")
            lines.append(f"{ds} & {pl} & {name} & {avg('mse'):.3f} & {cq} & "
                         f"{picp:.3f} & {mpiw:.3f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(OUT, "table_prob_p15.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")

    # claim_facts.json: every quantity quoted in the manuscript prose, derived here so that
    # no sentence in the paper carries a hand-typed number.
    facts = {"total_runs": sum(r["n_seeds"] for r in rows), "groups": len(rows)}

    def rng(phase, key, alt=None):
        vals = []
        for d in sorted(os.listdir(RUNS)):
            info = parse_id(d)
            mp = os.path.join(RUNS, d, "metrics.json")
            if not info or info[0] != phase or not os.path.exists(mp):
                continue
            m = json.load(open(mp))
            v = m.get(key, m.get(alt)) if alt else m.get(key)
            if v is not None:
                vals.append(v)
        if not vals:
            return None
        return {"n": len(vals), "min": round(min(vals), 4),
                "max": round(max(vals), 4), "mean": round(st.mean(vals), 4)}

    facts["sampling_picp90"] = rng("p15", "picp_90")
    facts["sampling_mpiw90"] = rng("p15", "mpiw_90")
    facts["quantile_picp90"] = rng("p15b", "q_picp_90")
    facts["quantile_mpiw90"] = rng("p15b", "q_mpiw_90")
    facts["sampling_mse"] = rng("p15", "mse")
    facts["quantile_mse"] = rng("p15b", "mse")

    def worst_drop(phase, ref="full"):
        """Largest and smallest relative MSE change vs the reference variant, per phase."""
        sel = [r for r in rows if r["phase"] == phase]
        out = {}
        for r in sel:
            if r["variant"] == ref:
                continue
            b = next((x for x in sel if x["dataset"] == r["dataset"]
                      and x["pred_len"] == r["pred_len"] and x["variant"] == ref), None)
            if not b:
                continue
            d = 100.0 * (r["mse_mean"] - b["mse_mean"]) / b["mse_mean"]
            out.setdefault(r["variant"], []).append(
                {"dataset": r["dataset"], "H": r["pred_len"], "delta_pct": round(d, 2)})
        return out

    facts["p13_view_deltas"] = worst_drop("p13")
    facts["p14_fusion_deltas"] = worst_drop("p14")
    p19r = [r for r in rows if r["phase"] == "p19"]
    facts["p19_lookback"] = [{"dataset": r["dataset"], "L": int(r["variant"][2:]),
                              "mse": r["mse_mean"], "mae": r["mae_mean"]} for r in p19r]
    # Per-setting win/loss counts against each retrained baseline. These are descriptive counts
    # only. NO significance test is computed: the repeated runs are independent training runs of
    # one identical configuration (audit A1), so they do not license a paired significance claim.
    p16rows = [r for r in rows if r["phase"] == "p16"]
    ours11 = {(r["dataset"], r["pred_len"]): r for r in rows if r["phase"] == "p11"}
    counts = {}
    for mdl in sorted({r["variant"] for r in p16rows}):
        wins = losses = 0
        for r in p16rows:
            if r["variant"] != mdl:
                continue
            o = ours11.get((r["dataset"], r["pred_len"]))
            if not o:
                continue
            if o["mse_mean"] < r["mse_mean"]:
                wins += 1
            elif o["mse_mean"] > r["mse_mean"]:
                losses += 1
        counts[mdl] = {"ours_better": wins, "ours_worse": losses, "n": wins + losses}
    facts["per_setting_counts_vs_baselines"] = counts
    facts["replicate_spread_summary"] = {
        "note": "spread across independent training runs of ONE identical configuration "
                "(run-to-run variability, not seed variance -- audit A1)",
        "max_mse_std": max((r["mse_std"] for r in rows if r["n_seeds"] > 1), default=0.0),
        "n_replicated_groups": sum(1 for r in rows if r["n_seeds"] > 1),
        "n_groups_std_below_0.01": sum(1 for r in rows
                                       if r["n_seeds"] > 1 and r["mse_std"] < 0.01),
    }
    facts["p11s_multiseed"] = p11s_facts(rows, groups)
    facts["excluded_degraded_runs"] = excluded
    try:
        facts["vae_reconstruction"] = facts_recon
    except NameError:
        pass
    facts["runs_per_phase"] = {}

    bad = [r for r in rows if not r["invariant_ok"]]
    print(f"aggregated {len(rows)} groups from {sum(r['n_seeds'] for r in rows)} runs -> {OUT}")
    by_phase = defaultdict(int)
    for r in rows:
        by_phase[r["phase"]] += r["n_seeds"]
    print("runs per phase: " + ", ".join(f"{k}={v}" for k, v in sorted(by_phase.items())))
    print(f"invariant violations: {len(bad)}")
    for r in bad:
        print("  VIOLATION", r["phase"], r["dataset"], r["pred_len"], r["variant"])
    if pending_cells:
        print(f"pending (no completed run yet): {len(pending_cells)}")
        for p in pending_cells:
            print("  PENDING", p)
    with open(os.path.join(OUT, "pending_cells.json"), "w") as f:
        json.dump({"pending": pending_cells,
                   "runs_per_phase": dict(sorted(by_phase.items())),
                   "invariant_violations": len(bad)}, f, indent=2)
    facts["runs_per_phase"] = dict(sorted(by_phase.items()))
    facts["invariant_violations"] = len(bad)
    facts["pending_cells"] = pending_cells
    with open(os.path.join(OUT, "claim_facts.json"), "w") as f:
        json.dump(facts, f, indent=2)


if __name__ == "__main__":
    main()
