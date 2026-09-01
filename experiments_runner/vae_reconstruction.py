#!/usr/bin/env python3
"""Measure reconstruction error of the visual views through the autoencoder (R1.2/R5.1/R7.5).

Reviewers R1.2, R5.1 and R7.5 asked whether a VAE pretrained on natural images preserves the
structure of time-series-derived views. The existing P0.3 control answers that indirectly, via
downstream forecasting MSE. This script measures it directly: encode each view, decode it, and
compare against the input.

Scope and honesty notes
-----------------------
* The **frozen** pretrained SD-VAE is measured exactly as the paper deploys it: it is never
  trained, so an encode/decode pass here reproduces its behaviour in the reported runs.
* The fine-tuned / TS-autoencoder / direct modes are trained end-to-end and their weights were
  not retained (per-run checkpoints are deleted after each run's evidence is written), so their
  reconstruction cannot be measured now without re-training. They are therefore NOT reported
  here; the downstream comparison in the P0.3 table remains their evidence.
* To make the absolute error interpretable, two training-free references at the *same*
  compression budget are reported: (i) `resample`, bilinear downsampling to the VAE's spatial
  latent resolution and back, and (ii) `mean`, predicting each view's own mean (the trivial
  predictor whose error equals the view's variance). Explained variance is reported so the
  numbers are scale-free.

Inference only, no training, no gradient. Usage:
    python experiments_runner/vae_reconstruction.py --datasets ETTh1 Weather --device cpu
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

RUNNER = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(RUNNER)
OUT = os.path.join(RUNNER, "aggregated")
sys.path.insert(0, REPO)

DATASETS = {
    "ETTh1": dict(data="ETTh1", root_path="./dataset/ETT-small/", data_path="ETTh1.csv",
                  enc_in=7, periodicity=24),
    "Weather": dict(data="custom", root_path="./dataset/weather/", data_path="weather.csv",
                    enc_in=21, periodicity=24),
}
VIEWS = ("seg", "gaf", "rp")


class Cfg:
    """Minimal config exposing the attributes MT2VEncoder reads."""

    def __init__(self, **kw):
        self.image_size = 64
        self.periodicity = 24
        self.interpolation = "bilinear"
        self.save_debug_images = False
        self.gaf_method = "summation"
        self.rp_threshold = "point"
        self.rp_percentage = 10
        self.use_fast_mode = False
        self.save_images = False
        for k, v in kw.items():
            setattr(self, k, v)


def ssim(a, b, window=7, c1=0.01 ** 2, c2=0.03 ** 2):
    """Mean SSIM over a batch of [N,1,H,W] tensors in [0,1], uniform window.

    Implemented locally because scikit-image/torchmetrics are not installed in this env.
    """
    pad = window // 2
    kernel = torch.ones(1, 1, window, window, device=a.device, dtype=a.dtype) / (window ** 2)

    def flt(x):
        return F.conv2d(F.pad(x, (pad,) * 4, mode="reflect"), kernel)

    mu_a, mu_b = flt(a), flt(b)
    sa = flt(a * a) - mu_a ** 2
    sb = flt(b * b) - mu_b ** 2
    sab = flt(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * sab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2)
    return float((num / den).clamp(-1, 1).mean())


def stats(ref, rec):
    """MSE, MAE, explained variance and SSIM between reference and reconstruction."""
    mse = float(((ref - rec) ** 2).mean())
    mae = float((ref - rec).abs().mean())
    var = float(ref.var(unbiased=False))
    return {"mse": mse, "mae": mae,
            "explained_variance": (1.0 - mse / var) if var > 0 else float("nan"),
            "ssim": ssim(ref, rec)}


def small_ae():
    """The lightweight conv autoencoder used by the ts_ae and direct modes (same architecture)."""
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(64, 4, 3, 1, 1),
        nn.Conv2d(4, 64, 3, 1, 1), nn.ReLU(),
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ETTh1", "Weather"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_windows", type=int, default=256,
                    help="held-out test windows per dataset")
    ap.add_argument("--seq_len", type=int, default=96)
    ap.add_argument("--train_small_ae", type=int, default=0,
                    help="steps to train the small conv AE directly on reconstruction, as a "
                         "favourable upper bound for the ts_ae/direct modes (0 = skip)")
    args = ap.parse_args()

    from diffusers import AutoencoderKL
    from src.LDM4TS.VE import MT2VEncoder
    from data_provider.data_factory import data_provider

    device = torch.device(args.device)
    print(f"device={device}  windows/dataset={args.max_windows}  batch={args.batch_size}")

    # Exactly the autoencoder the paper uses, in eval mode, never trained.
    vae = AutoencoderKL.from_pretrained(
        "CompVis/stable-diffusion-v1-4", subfolder="vae").to(device).eval()
    latent_hw = 64 // 8  # SD-VAE downsamples 8x spatially

    results = []
    for ds in args.datasets:
        d = DATASETS[ds]
        cfg = Cfg(periodicity=d["periodicity"])
        ve = MT2VEncoder(cfg).to(device).eval()

        # Held-out test split, same loader the experiments use.
        class A:
            pass
        a = A()
        for k, v in dict(task_name="long_term_forecast", data=d["data"],
                         root_path=d["root_path"], data_path=d["data_path"],
                         features="M", target="OT", freq="h", embed="timeF",
                         seq_len=args.seq_len, label_len=48, pred_len=96,
                         batch_size=args.batch_size, num_workers=0, seasonal_patterns=None,
                         percent=100, augmentation_ratio=0).items():
            setattr(a, k, v)
        _, loader = data_provider(a, "test")

        # Optional: train the small conv AE on the reconstruction objective itself. In the
        # forecasting pipeline the ts_ae/direct autoencoders never receive a reconstruction loss
        # (they are trained only through the forecasting loss), so this is a deliberately
        # generous upper bound on how well that architecture could preserve the views.
        small = {}
        if args.train_small_ae:
            for view in VIEWS:
                net = small_ae().to(device).train()
                opt = torch.optim.Adam(net.parameters(), lr=1e-3)
                steps = 0
                while steps < args.train_small_ae:
                    for batch in loader:
                        xb = batch[0].float().to(device)
                        with torch.no_grad():
                            tgt = ve(xb.permute(0, 2, 1), method=view)
                        loss = F.mse_loss(net(tgt), tgt)
                        opt.zero_grad(); loss.backward(); opt.step()
                        steps += 1
                        if steps >= args.train_small_ae:
                            break
                small[view] = net.eval()
                print(f"  [{ds}/{view}] small-AE trained {steps} steps, "
                      f"final recon loss {float(loss):.5f}")

        methods = ["vae", "resample", "mean"] + (["small_ae"] if small else [])
        acc = {v: {m: [] for m in methods} for v in VIEWS}
        n_seen = 0
        t0 = time.time()
        with torch.no_grad():
            for batch in loader:
                x = batch[0].float().to(device)               # [B, L, D]
                for view in VIEWS:
                    # MT2VEncoder expects [B, D, L] (channel-first), as in model.py
                    img1 = ve(x.permute(0, 2, 1), method=view)   # [B,1,H,W] in [0,1]
                    img3 = img1.repeat(1, 3, 1, 1)               # stacked as a 3-channel image
                    lat = vae.encode(img3).latent_dist.mean * 0.18215
                    rec = vae.decode(lat / 0.18215).sample
                    rec1 = rec.mean(dim=1, keepdim=True).clamp(0, 1)
                    acc[view]["vae"].append(stats(img1, rec1))

                    # Training-free reference at the same spatial compression.
                    shrunk = F.interpolate(img1, size=(latent_hw, latent_hw),
                                           mode="bilinear", align_corners=False)
                    up = F.interpolate(shrunk, size=img1.shape[-2:], mode="bilinear",
                                       align_corners=False).clamp(0, 1)
                    acc[view]["resample"].append(stats(img1, up))

                    # Trivial predictor: each view's own mean.
                    mu = img1.mean(dim=(-2, -1), keepdim=True).expand_as(img1)
                    acc[view]["mean"].append(stats(img1, mu))

                    if small:
                        acc[view]["small_ae"].append(
                            stats(img1, small[view](img1).clamp(0, 1)))
                n_seen += x.size(0)
                if n_seen >= args.max_windows:
                    break

        for view in VIEWS:
            for method, rows in acc[view].items():
                agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                agg.update(dataset=ds, view=view, method=method, n_windows=n_seen)
                results.append(agg)
                print(f"  {ds:8s} {view:4s} {method:9s} "
                      f"mse={agg['mse']:.5f} mae={agg['mae']:.5f} "
                      f"ev={agg['explained_variance']:.4f} ssim={agg['ssim']:.4f}")
        print(f"  {ds}: {n_seen} windows in {time.time()-t0:.1f}s")

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "vae_reconstruction.json"), "w") as f:
        json.dump({"note": "Frozen pretrained SD-VAE measured as deployed (never trained). "
                           "Fine-tuned/ts_ae/direct modes are trained end-to-end and their "
                           "weights were not retained, so they are not measured here.",
                   "vae": "CompVis/stable-diffusion-v1-4 (vae), fp32, eval",
                   "rows": results}, f, indent=2)
    print(f"-> {os.path.join(OUT, 'vae_reconstruction.json')}")


if __name__ == "__main__":
    main()
