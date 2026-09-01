#!/usr/bin/env python3
"""Two-GPU parallel experiment scheduler for LDM4TS revision (Phase 5).

Reads a job queue (JSONL), runs jobs across the available GPUs (default 0 and 1),
one job per GPU at a time, via run_experiment.py. Writes a live status board to
STATUS.json and appends per-job results. Resilient: skips jobs already completed
(evidence.yaml with completed status exists).

Usage:
  python experiments_runner/scheduler.py --queue experiments_runner/queue_p0.jsonl \
      --gpus 0,1

Each queue line is a JSON object:
  {"exp_id": "...", "purpose": "...", "reviewers": "...", "seed": 1,
   "data_file": "./dataset/ETT-small/ETTh1.csv", "args": ["--task_name", ...]}
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime

RUNNER_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(RUNNER_DIR)
RUNS_DIR = os.path.join(RUNNER_DIR, "runs")
# Overridable so two schedulers can run concurrently on different GPUs without one
# clobbering the other's status board / completion flag.
STATUS_PATH = os.path.join(RUNNER_DIR, "STATUS.json")
DONE_FLAG = "/root/exp_all_done.flag"
_lock = threading.Lock()
_status = {}


def already_done(exp_id):
    ev = os.path.join(RUNS_DIR, exp_id, "evidence.yaml")
    if not os.path.exists(ev):
        return False
    with open(ev) as f:
        return "completion_status: completed" in f.read()


def write_status():
    with _lock:
        with open(STATUS_PATH, "w") as f:
            json.dump({"updated": datetime.now().isoformat(), "jobs": _status}, f, indent=2)


def set_status(exp_id, **kw):
    with _lock:
        _status.setdefault(exp_id, {}).update(kw)
    write_status()


def run_job(job, gpu):
    exp_id = job["exp_id"]
    if already_done(exp_id):
        set_status(exp_id, state="skipped(done)", gpu=gpu)
        return
    set_status(exp_id, state="running", gpu=gpu, start=datetime.now().isoformat())
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [sys.executable, os.path.join(RUNNER_DIR, "run_experiment.py"),
           "--exp_id", exp_id, "--purpose", job.get("purpose", ""),
           "--reviewers", job.get("reviewers", ""), "--seed", str(job.get("seed", 2024)),
           "--data_files", job.get("data_file", ""), "--"] + job["args"]
    t0 = time.time()
    log = os.path.join(RUNS_DIR, exp_id + ".sched.log")
    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(log, "w") as lf:
        rc = subprocess.run(cmd, cwd=REPO_DIR, env=env, stdout=lf,
                            stderr=subprocess.STDOUT, text=True).returncode
    dt = time.time() - t0
    metrics = {}
    mp = os.path.join(RUNS_DIR, exp_id, "metrics.json")
    if os.path.exists(mp):
        with open(mp) as f:
            metrics = json.load(f)
    set_status(exp_id, state="done" if rc == 0 else f"failed(rc={rc})",
               gpu=gpu, elapsed_s=round(dt, 1), end=datetime.now().isoformat(),
               metrics=metrics)


def gpu_worker(gpu, job_iter, lock):
    while True:
        with lock:
            try:
                job = next(job_iter)
            except StopIteration:
                return
        run_job(job, gpu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--slots_per_gpu", type=int, default=1,
                    help="concurrent jobs per GPU (use >1 only for light jobs)")
    ap.add_argument("--status", default=None,
                    help="status board path (default STATUS.json); set this when a second "
                         "scheduler runs concurrently so the boards do not overwrite each other")
    ap.add_argument("--done_flag", default=None,
                    help="file to touch when every job is complete (default "
                         "/root/exp_all_done.flag); give each scheduler its own")
    args = ap.parse_args()
    global STATUS_PATH, DONE_FLAG
    if args.status:
        STATUS_PATH = args.status
    if args.done_flag:
        DONE_FLAG = args.done_flag

    jobs = []
    with open(args.queue) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                jobs.append(json.loads(line))
    for j in jobs:
        _status[j["exp_id"]] = {"state": "queued"}
    write_status()

    gpus = [g.strip() for g in args.gpus.split(",")]
    job_iter = iter(jobs)
    it_lock = threading.Lock()
    # slots_per_gpu>1 packs several light jobs (e.g. baselines, ~5GB each) onto one GPU to
    # raise throughput. Heavy LDM4TS jobs should use 1.
    workers = [g for g in gpus for _ in range(max(1, args.slots_per_gpu))]
    threads = [threading.Thread(target=gpu_worker, args=(g, job_iter, it_lock))
               for g in workers]
    print(f"Scheduler: {len(jobs)} jobs across GPUs {gpus} x {args.slots_per_gpu} slots")
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    write_status()
    done = sum(1 for s in _status.values() if s.get("state") in ("done", "skipped(done)"))
    print(f"Scheduler finished: {done}/{len(jobs)} done")
    # Signal the watchdog to stop respawning once every job is complete.
    if done == len(jobs):
        open(DONE_FLAG, "w").close()


if __name__ == "__main__":
    main()
