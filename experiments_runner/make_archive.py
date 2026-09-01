#!/usr/bin/env python3
"""Snapshot the experimental record into revision_docs/results_archive/<UTC-date>/.

Self-contained and read-only with respect to the live runner: copies aggregated tables,
per-run metrics.json + evidence.yaml, STATUS.json and the queue files, records the paths and
sizes of the excluded stdout.log files, and emits MANIFEST.md + README.md.

Usage: python experiments_runner/make_archive.py [--date YYYY-MM-DD]
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess

RUNNER = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(RUNNER)
RUNS = os.path.join(RUNNER, "runs")
AGG = os.path.join(RUNNER, "aggregated")


def sh(*cmd):
    try:
        return subprocess.check_output(cmd, cwd=REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"))
    args = ap.parse_args()

    dest = os.path.join(REPO, "revision_docs", "results_archive", args.date)
    os.makedirs(dest, exist_ok=True)
    for sub in ("aggregated", "runs", "queues"):
        os.makedirs(os.path.join(dest, sub), exist_ok=True)

    # 1. aggregated outputs: summary.{json,csv}, every generated table, claim facts
    copied_agg = []
    for f in sorted(os.listdir(AGG)):
        if f.endswith((".tex", ".json", ".csv")):
            shutil.copy2(os.path.join(AGG, f), os.path.join(dest, "aggregated", f))
            copied_agg.append(f)

    # 2. per-run evidence, excluding stdout.log but recording its path and size
    logs, n_metrics, n_evidence = [], 0, 0
    phases, hashes = {}, {}
    commits = {}
    for d in sorted(os.listdir(RUNS)):
        src = os.path.join(RUNS, d)
        if not os.path.isdir(src):
            continue
        out = os.path.join(dest, "runs", d)
        os.makedirs(out, exist_ok=True)
        for name in ("metrics.json", "evidence.yaml"):
            p = os.path.join(src, name)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(out, name))
                if name == "metrics.json":
                    n_metrics += 1
                else:
                    n_evidence += 1
        lp = os.path.join(src, "stdout.log")
        if os.path.exists(lp):
            logs.append({"run": d, "path": os.path.relpath(lp, REPO),
                         "size_bytes": os.path.getsize(lp)})
        ph = d.split("_")[0]
        phases.setdefault(ph, {"dirs": 0, "with_mse": 0})
        phases[ph]["dirs"] += 1
        mp = os.path.join(src, "metrics.json")
        if os.path.exists(mp):
            try:
                if "mse" in json.load(open(mp)):
                    phases[ph]["with_mse"] += 1
            except Exception:
                pass
        ep = os.path.join(src, "evidence.yaml")
        if os.path.exists(ep):
            txt = open(ep, errors="replace").read()
            if "code_commit: " in txt:
                c = txt.split("code_commit: ")[1].split()[0]
                commits[c] = commits.get(c, 0) + 1
            for line in txt.splitlines():
                line = line.strip()
                if line.startswith("./dataset/") and ": " in line:
                    k, v = line.split(": ", 1)
                    hashes.setdefault(k, set()).add(v.strip())

    with open(os.path.join(dest, "excluded_stdout_logs.json"), "w") as f:
        json.dump({"note": "stdout.log files are NOT copied; paths are relative to code_working",
                   "count": len(logs),
                   "total_bytes": sum(x["size_bytes"] for x in logs),
                   "files": logs}, f, indent=2)

    # 3. runner state and queues
    for f in ("STATUS.json",):
        p = os.path.join(RUNNER, f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(dest, f))
    qs = []
    for f in sorted(os.listdir(RUNNER)):
        if f.startswith("queue_") and f.endswith(".jsonl"):
            shutil.copy2(os.path.join(RUNNER, f), os.path.join(dest, "queues", f))
            qs.append((f, sum(1 for _ in open(os.path.join(RUNNER, f)))))

    # 4. code snapshot of the scripts that produced the numbers
    os.makedirs(os.path.join(dest, "code"), exist_ok=True)
    for rel in ("experiments_runner/aggregate.py", "experiments_runner/run_experiment.py",
                "experiments_runner/scheduler.py", "experiments_runner/gen_queue.py",
                "run_ldm.py"):
        p = os.path.join(REPO, rel)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(dest, "code", os.path.basename(rel)))

    commit = sh("git", "rev-parse", "HEAD")
    branch = sh("git", "rev-parse", "--abbrev-ref", "HEAD")
    facts = {}
    fp = os.path.join(AGG, "claim_facts.json")
    if os.path.exists(fp):
        facts = json.load(open(fp))

    # checksum of every archived evidence file, so tampering is detectable
    h = hashlib.sha256()
    for root, _, files in os.walk(os.path.join(dest, "runs")):
        for f in sorted(files):
            h.update(open(os.path.join(root, f), "rb").read())
    evidence_digest = h.hexdigest()

    with open(os.path.join(dest, "archive_index.json"), "w") as f:
        json.dump({"utc_date": args.date, "git_commit": commit, "git_branch": branch,
                   "runs_dirs": sum(p["dirs"] for p in phases.values()),
                   "metrics_json_copied": n_metrics, "evidence_yaml_copied": n_evidence,
                   "phases": phases, "aggregated_files": copied_agg,
                   "queues": dict(qs),
                   "dataset_sha256": {k: sorted(v) for k, v in sorted(hashes.items())},
                   "code_commits_across_runs": dict(sorted(commits.items(),
                                                           key=lambda x: -x[1])),
                   "evidence_tree_sha256": evidence_digest,
                   "runs_per_phase_with_metrics": facts.get("runs_per_phase", {}),
                   "invariant_violations": facts.get("invariant_violations"),
                   "pending_cells": facts.get("pending_cells", [])}, f, indent=2)

    print(f"archive -> {dest}")
    print(f"  metrics.json {n_metrics}, evidence.yaml {n_evidence}, "
          f"stdout.log excluded {len(logs)} ({sum(x['size_bytes'] for x in logs)/1e6:.1f} MB)")
    print(f"  commit {commit} ({branch}); evidence tree sha256 {evidence_digest[:16]}...")
    print(f"  phases: " + ", ".join(f"{k}={v['with_mse']}/{v['dirs']}"
                                    for k, v in sorted(phases.items())))


if __name__ == "__main__":
    main()
