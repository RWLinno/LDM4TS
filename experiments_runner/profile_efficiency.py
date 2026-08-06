#!/usr/bin/env python3
"""Efficiency profiler for LDM4TS (P1.7, answers R7.13).

Reports, under declared hardware/precision:
  - total parameters (incl. frozen BERT + SD-VAE) and trainable parameters
  - a per-module breakdown (frozen vs trainable)
  - model size on disk (MB)
  - peak GPU memory for a forward pass
  - preprocessing cost (multi-view image construction)
  - one-sample point-forecast latency
  - 100-sample probabilistic-forecast latency (predict_samples)
  - warm-up, batch size, precision, hardware

Usage:
  CUDA_VISIBLE_DEVICES=1 python experiments_runner/profile_efficiency.py --dataset ETTh1
Writes JSON to experiments_runner/runs/efficiency_<dataset>.json.
"""
import argparse
import json
import os
import sys
import time
import types
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.LDM4TS import model as ldm_model

DS = {"ETTh1": 7, "Weather": 21, "ECL": 321, "Traffic": 862}


def make_config(enc_in, seq_len=96, pred_len=96):
    return types.SimpleNamespace(
        task_name="long_term_forecast", seq_len=seq_len, label_len=seq_len // 2,
        pred_len=pred_len, enc_in=enc_in, dec_in=enc_in, c_out=enc_in,
        d_model=128, d_ff=768, d_ldm=256, d_fusion=256, n_heads=2, e_layers=2,
        d_layers=1, factor=1, dropout=0.1, activation="gelu", embed="timeF", freq="h",
        output_attention=False, patch_len=16, stride=8, padding=8, patch_size=16,
        image_size=64, unet_layers=1, freeze_ldm=True, save_images=False, use_ddim=True,
        inference_steps=20, beta_start=0.00085, beta_end=0.012, num_timesteps=300,
        align_const=0.4, norm_const=0.4, interpolation="bilinear", periodicity=96,
        num_samples=100, uncertainty_method="diffusion", pred_noise_level=0.0,
        content="A time series dataset.", output_type="full", vae_mode="frozen", tc_mode="bert",
    )


def module_param_breakdown(model):
    groups = {}
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        if name.startswith("diffusion_encoder."):
            top = "diffusion_encoder." + name.split(".")[1]
        g = groups.setdefault(top, {"total": 0, "trainable": 0})
        g["total"] += p.numel()
        if p.requires_grad:
            g["trainable"] += p.numel()
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ETTh1")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_in = DS.get(args.dataset, 7)
    cfg = make_config(enc_in)
    torch.manual_seed(0)
    model = ldm_model.Model(cfg).float().to(dev).eval()

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    groups = module_param_breakdown(model)

    # model size on disk
    tmp = "/tmp/_ldm_size.pth"
    torch.save(model.state_dict(), tmp)
    size_mb = os.path.getsize(tmp) / 1e6
    os.remove(tmp)

    def batch():
        return (torch.randn(args.batch_size, cfg.seq_len, enc_in, device=dev),
                torch.randn(args.batch_size, cfg.seq_len, 4, device=dev),
                torch.zeros(args.batch_size, cfg.label_len + cfg.pred_len, enc_in, device=dev),
                torch.randn(args.batch_size, cfg.label_len + cfg.pred_len, 4, device=dev))

    # preprocessing cost (multi-view image construction only)
    x = batch()[0]
    xt = x.permute(0, 2, 1)
    if dev.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(args.iters):
        with torch.no_grad():
            _ = model.mt2v_encoder(xt, method='seg', save_images=False)
            _ = model.mt2v_encoder(xt, method='gaf', save_images=False)
            _ = model.mt2v_encoder(xt, method='rp', save_images=False)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    preproc_ms = (time.time() - t0) / args.iters * 1000

    # 1-sample point latency
    b = batch()
    for _ in range(args.warmup):
        with torch.no_grad():
            _ = model(*b)
    if dev.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(args.iters):
        with torch.no_grad():
            _ = model(*b)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    point_ms = (time.time() - t0) / args.iters * 1000
    peak_mem_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else -1

    # 100-sample probabilistic latency
    t0 = time.time()
    with torch.no_grad():
        samples, _ = model.predict_samples(*b, num_samples=100)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    prob100_ms = (time.time() - t0) * 1000

    report = {
        "dataset": args.dataset, "enc_in": enc_in,
        "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "precision": "fp32 (model); VAE loaded fp16 then used in fp32 pipeline",
        "batch_size": args.batch_size, "warmup": args.warmup, "iters": args.iters,
        "total_params": total, "trainable_params": trainable,
        "total_params_M": round(total / 1e6, 2), "trainable_params_M": round(trainable / 1e6, 2),
        "model_size_MB": round(size_mb, 1),
        "peak_forward_mem_MB": round(peak_mem_mb, 1),
        "preprocessing_ms_per_batch": round(preproc_ms, 2),
        "point_latency_ms": round(point_ms, 2),
        "prob_100sample_latency_ms": round(prob100_ms, 1),
        "param_breakdown_M": {k: {"total": round(v["total"]/1e6, 3),
                                  "trainable": round(v["trainable"]/1e6, 3)}
                              for k, v in sorted(groups.items())},
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs",
                       f"efficiency_{args.dataset}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
