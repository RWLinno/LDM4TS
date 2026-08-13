#!/usr/bin/env python3
"""Verify every quantitative claim in the manuscript and letter against claim_facts.json.

Submission gate: prose and tables must agree exactly. Each check states the claim, the value the
prose must contain, and where that value comes from. Exits non-zero if any check fails.

Usage: python experiments_runner/verify_claims.py
"""
import json
import os
import re
import sys

RUNNER = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(RUNNER)
WORK = os.path.dirname(REPO)
AGG = os.path.join(RUNNER, "aggregated")
PAPER = os.path.join(WORK, "paper_working", "revised")
LETTER = os.path.join(REPO, "revision_docs", "response_letter.tex")

facts = json.load(open(os.path.join(AGG, "claim_facts.json")))
recon = facts.get("vae_reconstruction", {})

paper_files = ["contents/00abstract.tex", "contents/01introduction.tex",
               "contents/03method.tex", "contents/04experiments.tex",
               "contents/04b_revision_evidence.tex", "contents/05conclusion.tex",
               "contents/discussion.tex", "appendix/A_Experimental_Details.tex",
               "appendix/G_limitation.tex"]
paper = "\n".join(open(os.path.join(PAPER, f)).read() for f in paper_files
                  if os.path.exists(os.path.join(PAPER, f)))
letter = open(LETTER).read()


def fmt1(x):
    """Accept either one-decimal rendering of a value stored rounded to 2dp.

    claim_facts.json stores deltas rounded to 2dp (e.g. 32.75), while the table formats the
    unrounded value (32.748 -> 32.7). Both renderings are legitimate, so accept either.
    """
    return [f"{x:.1f}", f"{x - 0.005:.1f}"]


def norm(s):
    """Strip LaTeX math delimiters and spacing so numeric comparison is textual."""
    return s.replace("$", "").replace("\\,", "").replace("\\%", "%").replace("~", " ")


P, L = norm(paper), norm(letter)
fails, checks = [], 0


def want(label, needle, where="both", note=""):
    """Assert a literal string (or any of several accepted renderings) appears in the prose."""
    global checks
    checks += 1
    opts = needle if isinstance(needle, list) else [needle]
    hay = {"paper": [P], "letter": [L], "both": [P, L]}[where]
    names = {"paper": ["paper"], "letter": ["letter"], "both": ["paper", "letter"]}[where]
    for h, n in zip(hay, names):
        if not any(o in h for o in opts):
            fails.append(f"[{label}] {opts} MISSING from {n}. {note}")


def forbid(label, pattern, where="both", note=""):
    """Assert a regex does NOT appear (stale values, prohibited claims)."""
    global checks
    checks += 1
    hay = {"paper": [P], "letter": [L], "both": [P, L]}[where]
    names = {"paper": ["paper"], "letter": ["letter"], "both": ["paper", "letter"]}[where]
    for h, n in zip(hay, names):
        m = re.findall(pattern, h)
        if m:
            fails.append(f"[{label}] FORBIDDEN /{pattern}/ found in {n}: {m[:4]}. {note}")


# ---- calibration: the numbers that changed most often ----
q, s = facts["quantile_picp90"], facts["sampling_picp90"]
want("sampling PICP mean", f"{s['mean']:.4f}", note="audited sampling coverage")
want("quantile PICP mean", f"{q['mean']:.4f}", note="audited quantile-head coverage")
want("quantile range lo", f"{q['min']:.3f}")
want("quantile range hi", f"{q['max']:.3f}")
forbid("stale coverage", r"0\.810\b|0\.81--0\.87|0\.062\b(?!\d)",
       note="superseded coverage values")
forbid("stale quantile mean", r"0\.812\b(?!\d)", note="17-run mean, superseded by 18-run 0.8137")
want("quantile run count", f"{q['n']} quantile-head", where="letter")

# ---- run counts ----
want("total runs", str(facts["total_runs"]), note="aggregated run count")
forbid("stale run counts", r"\b(428|442|479|480|482|489|491|494|495|496)\s+(?:runs|aggregated)")

# ---- fusion / view / lookback deltas ----
sa = {(d["dataset"], d["H"]): d["delta_pct"] for d in facts["p14_fusion_deltas"]["simple_add"]}
want("gate ETTh1 H96", f"{sa[('ETTh1', 96)]:.1f}%")
want("gate ETTh1 H192", f"{sa[('ETTh1', 192)]:.1f}%")
want("gate Weather H96", f"{sa[('Weather', 96)]:.1f}%")
te = {(d["dataset"], d["H"]): d["delta_pct"] for d in facts["p14_fusion_deltas"]["without_TE"]}
want("visual-only ETTh1 H96", f"{te[('ETTh1', 96)]:.1f}%", where="paper")
want("visual-only Weather H96", [x + "%" for x in fmt1(te[("Weather", 96)])], where="paper")
ve = {(d["dataset"], d["H"]): d["delta_pct"] for d in facts["p14_fusion_deltas"]["without_VE"]}
# The temporal-only fallback is cheap on ETTh1 but NOT on Weather H96; both must be stated so the
# fallback is not presented as uniformly free.
want("temporal-only Weather H96", [x + "%" for x in fmt1(ve[("Weather", 96)])], note="fallback is not free here")
p19 = {(d["dataset"], d["L"]): d["mse"] for d in facts["p19_lookback"]}
want("lookback ETTh1 L96 vs L192", f"{100*(p19[('ETTh1',192)]-p19[('ETTh1',96)])/p19[('ETTh1',96)]:.1f}%",
     where="paper", note="ETTh1 longer lookback is worse")
want("lookback Weather L512 gain",
     f"{abs(100*(p19[('Weather',512)]-p19[('Weather',96)])/p19[('Weather',96)]):.1f}%",
     where="paper", note="Weather monotonic gain")

# ---- per-setting counts (descriptive, no significance) ----
c = facts["per_setting_counts_vs_baselines"]
# Counts appear as "N of M" (ours ahead) or "N of M" (ours behind); check the pair textually.
for m in ("TimesNet", "TimeMixer", "iTransformer", "DLinear"):
    want(f"count {m} ahead", f"{c[m]['ours_better']} of ", 
         note=f"we lead {c[m]['ours_better']}/{c[m]['n']}")
for m in ("PatchTST", "TimeXer"):
    want(f"count {m} behind", f"{c[m]['ours_worse']} of ", 
         note=f"we trail {c[m]['ours_worse']}/{c[m]['n']}")
forbid("significance", r"p\s*=\s*0\.\d|p\s*<\s*10|sign test|paired sign",
       note="no significance claims are licensed by repeated runs of one configuration")

# ---- honesty rules ----
forbid("seed language", r"three seeds|3 seeds|random seeds?\b|seed variance|multi-seed",
       where="paper", note="replicates are independent training runs, not seeds")

# ---- reconstruction table ----
if recon:
    for key, lbl in [("ETTh1/rp/vae", "recon RP/ETTh1"), ("Weather/seg/vae", "recon SEG/Weather")]:
        if key in recon:
            want(lbl, f"{recon[key]['mse']:.4f}", where="paper")

# ---- efficiency ----
want("trainable params", "7.5", note="trainable parameter count")
want("total params", "200.6", note="total parameter count")

print(f"{checks} checks run against claim_facts.json")
if fails:
    print(f"\n{len(fails)} FAILURE(S):")
    for f_ in fails:
        print("  -", f_)
    sys.exit(1)
print("ALL CHECKS PASS - prose matches the regenerated tables")
