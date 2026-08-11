#!/usr/bin/env python3
"""Evidence-logging experiment runner for LDM4TS revision (Phase 5).

Wraps run_ldm.py, captures a machine-readable evidence record (YAML) + raw stdout log +
parsed metrics JSON per run, computes dataset file hashes, records git commit + env, and
checks the MAE<=sqrt(MSE) invariant. Follows EXPERIMENT_EVIDENCE_TEMPLATE.

Usage:
  python experiments_runner/run_experiment.py --exp_id p0_1_ETTh1_pl96_s1 \
      --purpose "P0.1 full-path main run" --reviewers "R1.6,R1.7" \
      --seed 1 -- <all run_ldm.py args...>

Everything after `--` is passed verbatim to run_ldm.py.
Outputs go to experiments_runner/runs/<exp_id>/.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

RUNNER_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(RUNNER_DIR)


def sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True).strip()
    except Exception:
        return "unknown"


def env_info():
    info = {"os": "unknown", "python": sys.version.split()[0]}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
    except Exception as e:
        info["torch_error"] = str(e)
    info["visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    return info


# Accept both "mse:0.19, mae:0.28" (long-term exp) and "mse: 0.19, mae: 0.28" (few-shot exp).
METRIC_RE = re.compile(r"mse:\s*([0-9.]+),\s*mae:\s*([0-9.]+)")


def parse_metrics(log_text):
    metrics = {}
    m = METRIC_RE.findall(log_text)
    if m:
        mse, mae = float(m[-1][0]), float(m[-1][1])
        metrics["mse"] = mse
        metrics["mae"] = mae
        metrics["sqrt_mse"] = mse ** 0.5
        metrics["mae_le_sqrt_mse"] = mae <= mse ** 0.5 + 1e-9
    tl = re.findall(r"Train Loss:\s*([0-9.]+)", log_text)
    vl = re.findall(r"Vali Loss:\s*([0-9.]+)", log_text)
    if tl:
        metrics["final_train_loss"] = float(tl[-1])
    if vl:
        metrics["final_vali_loss"] = float(vl[-1])
    # Probabilistic runs print 'MSE: x, MAE: y, CRPS: z, QICE: w' plus calibration diagnostics.
    pm = re.findall(r"MSE:\s*([0-9.]+),\s*MAE:\s*([0-9.]+),\s*CRPS:\s*([0-9.]+),\s*QICE:\s*([0-9.]+)",
                    log_text)
    if pm:
        mse, mae, crps, qice = (float(v) for v in pm[-1])
        metrics.update({"mse": mse, "mae": mae, "sqrt_mse": mse ** 0.5,
                        "mae_le_sqrt_mse": mae <= mse ** 0.5 + 1e-9,
                        "crps": crps, "qice": qice})
    # Learned-quantile-head calibration (D5.1): 'QPICP90: x, QMPIW90: y'
    qh = re.findall(r"QPICP90:\s*([0-9.]+),\s*QMPIW90:\s*([0-9.]+)", log_text)
    if qh:
        metrics["q_picp_90"] = float(qh[-1][0])
        metrics["q_mpiw_90"] = float(qh[-1][1])
    cal = re.findall(r"PICP90:\s*([0-9.]+),\s*MPIW90:\s*([0-9.]+),\s*NLL:\s*(-?[0-9.]+)", log_text)
    if cal:
        p, w, n = (float(v) for v in cal[-1])
        metrics.update({"picp_90": p, "mpiw_90": w, "nll": n})
    rel = re.findall(r"RELIABILITY:\s*(\{.*\})", log_text)
    if rel:
        try:
            metrics["reliability"] = json.loads(rel[-1])
        except Exception:
            pass
    lp = re.findall(r"Learnable model parameters:\s*([0-9,]+)", log_text)
    tp = re.findall(r"Total model parameters:\s*([0-9,]+)", log_text)
    if lp:
        metrics["trainable_params"] = int(lp[-1].replace(",", ""))
    if tp:
        metrics["total_params"] = int(tp[-1].replace(",", ""))
    return metrics


def yaml_dump(d, indent=0):
    """Minimal YAML dumper (no external dep)."""
    lines = []
    pad = "  " * indent
    for k, v in d.items():
        if isinstance(v, dict):
            lines.append(f"{pad}{k}:")
            lines.append(yaml_dump(v, indent + 1))
        elif isinstance(v, list):
            lines.append(f"{pad}{k}:")
            for item in v:
                lines.append(f"{pad}  - {item}")
        else:
            lines.append(f"{pad}{k}: {v}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_id", required=True)
    ap.add_argument("--purpose", default="")
    ap.add_argument("--reviewers", default="")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--data_files", default="", help="comma-separated dataset CSVs to hash")
    ap.add_argument("passthrough", nargs=argparse.REMAINDER,
                    help="args after -- passed to run_ldm.py")
    args = ap.parse_args()

    run_args = args.passthrough
    if run_args and run_args[0] == "--":
        run_args = run_args[1:]

    out_dir = os.path.join(RUNNER_DIR, "runs", args.exp_id)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "stdout.log")

    data_hashes = {f: sha256(f) for f in args.data_files.split(",") if f}

    start = datetime.now().isoformat()
    t0 = time.time()
    cmd = [sys.executable, "run_ldm.py"] + run_args
    with open(log_path, "w") as logf:
        logf.write(f"# CMD: {' '.join(cmd)}\n\n")
        logf.flush()
        proc = subprocess.run(cmd, cwd=REPO_DIR, stdout=logf,
                              stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - t0
    end = datetime.now().isoformat()

    with open(log_path) as f:
        log_text = f.read()
    metrics = parse_metrics(log_text)
    status = "completed" if proc.returncode == 0 else f"failed(rc={proc.returncode})"

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    record = {
        "identity": {
            "experiment_id": args.exp_id,
            "purpose": args.purpose,
            "linked_reviewer_items": args.reviewers,
            "code_commit": git_commit(),
            "command": " ".join(cmd),
            "start_time": start,
            "end_time": end,
            "elapsed_seconds": round(elapsed, 1),
            "completion_status": status,
        },
        "environment": env_info(),
        "data": {"file_hashes": data_hashes},
        "model_and_optimization": {"seed": args.seed},
        "outputs": {
            "stdout_stderr_log": log_path,
            "metrics_json": os.path.join(out_dir, "metrics.json"),
        },
        "verification": {
            "metrics": metrics,
            "mae_le_sqrt_mse": metrics.get("mae_le_sqrt_mse", "n/a"),
            "approved_for_manuscript": False,
        },
    }
    with open(os.path.join(out_dir, "evidence.yaml"), "w") as f:
        f.write(yaml_dump(record) + "\n")

    # DISK MANAGEMENT: each checkpoint is ~769MB (saves frozen BERT+VAE too). We only need
    # the metrics/evidence, not the weights (author confirmed no checkpoints needed for tables,
    # D0.2). Delete ONLY THIS job's own checkpoint dir (matched by --model_id) so we never touch
    # a concurrently-running job's checkpoint on the other GPU.
    if status == "completed":
        model_id = None
        for i, a in enumerate(run_args):
            if a == "--model_id" and i + 1 < len(run_args):
                model_id = run_args[i + 1]; break
        ckpt_root = os.path.join(REPO_DIR, "checkpoints")
        removed = 0
        if model_id and os.path.isdir(ckpt_root):
            for d in os.listdir(ckpt_root):
                # setting dir embeds model_id: long_term_forecast_<model_id>_LDM4TS_...
                if f"_{model_id}_" in f"_{d}_":
                    pth = os.path.join(ckpt_root, d, "checkpoint.pth")
                    if os.path.exists(pth):
                        try:
                            os.remove(pth); removed += 1
                        except OSError:
                            pass
        if removed:
            print(f"[cleanup] removed {removed} own checkpoint(s) for {args.exp_id}")

    print(f"[{status}] {args.exp_id} | elapsed {elapsed:.0f}s | metrics={metrics}")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
