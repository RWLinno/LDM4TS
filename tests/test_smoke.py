"""LDM4TS smoke tests (Phase 3).

Cheap execution-path checks on random tensors. NOT scientific results - only verify
that the repaired code paths run, shapes are correct, the loss reaches the optimizer,
output_type routing works, probabilistic sampling works, seeds are deterministic, and
there is no target leakage.

Run:
    conda activate LDM4TS
    cd code_working
    python -m pytest tests/test_smoke.py -v
or:
    python tests/test_smoke.py
"""
import os
import sys
import types
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.LDM4TS import model as ldm_model


def _base_config(**overrides):
    """Minimal config matching run_ldm.py defaults, shrunk for speed."""
    c = types.SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=96, label_len=48, pred_len=24,
        enc_in=7, dec_in=7, c_out=7,
        d_model=32, d_ff=768, d_ldm=64, d_fusion=64,
        n_heads=2, e_layers=1, d_layers=1, factor=1,
        dropout=0.1, activation="gelu", embed="timeF", freq="h",
        output_attention=False,
        patch_len=16, stride=8, padding=8, patch_size=16,
        image_size=64, unet_layers=1,
        freeze_ldm=True, save_images=False, use_ddim=True, inference_steps=5,
        beta_start=0.00085, beta_end=0.012, num_timesteps=300,
        align_const=0.4, norm_const=0.4, interpolation="bilinear", periodicity=96,
        num_samples=4, uncertainty_method="diffusion", pred_noise_level=0.0,
        content="A test time series dataset for smoke testing.",
        output_type="full",
    )
    for k, v in overrides.items():
        setattr(c, k, v)
    return c


def _build(config, device):
    torch.manual_seed(2024)
    m = ldm_model.Model(config).float().to(device)
    return m


def _dummy_batch(config, device, B=2):
    x_enc = torch.randn(B, config.seq_len, config.enc_in, device=device)
    x_mark_enc = torch.randn(B, config.seq_len, 4, device=device)
    dec_inp = torch.zeros(B, config.label_len + config.pred_len, config.dec_in, device=device)
    x_mark_dec = torch.randn(B, config.label_len + config.pred_len, 4, device=device)
    return x_enc, x_mark_enc, dec_inp, x_mark_dec


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_forward_shape_full():
    """Full model forward returns [B, pred_len, c_out] and NOT a tuple."""
    c = _base_config()
    m = _build(c, DEVICE)
    m.eval()
    x = _dummy_batch(c, DEVICE)
    out = m(*x)
    assert not isinstance(out, tuple), "forward must return a tensor, not a tuple"
    assert out.shape == (2, c.pred_len, c.c_out), out.shape
    print("[OK] full forward shape", tuple(out.shape))


def test_output_type_routing():
    """Each output_type variant runs and gives the right shape (routing works)."""
    for ot in ["full", "without_TC", "without_FC", "without_VE", "without_TE",
               "without_ldm", "without_seg", "without_gaf", "without_rp", "simple_add"]:
        c = _base_config(output_type=ot)
        m = _build(c, DEVICE)
        m.eval()
        x = _dummy_batch(c, DEVICE)
        out = m(*x)
        assert out.shape == (2, c.pred_len, c.c_out), (ot, out.shape)
        # confirm the flag is actually honored (not silently forced to without_TC)
        assert m.output_type == ot, f"output_type not honored: {m.output_type} != {ot}"
        print(f"[OK] routing {ot}")


def test_tc_fc_coexist_in_full():
    """In full mode both TC and FC must be active (not mutually exclusive)."""
    c = _base_config(output_type="full")
    m = _build(c, DEVICE)
    m.train()
    x = _dummy_batch(c, DEVICE)
    # Instrument diffusion_encoder to capture TC/FC actually passed
    captured = {}
    orig = m.diffusion_encoder.forward
    def spy(image_input, TC=None, FC=None, stochastic=False, TC_numeric=None):
        captured["TC"] = TC
        captured["FC"] = FC
        return orig(image_input, TC=TC, FC=FC, stochastic=stochastic, TC_numeric=TC_numeric)
    m.diffusion_encoder.forward = spy
    _ = m(*x)
    assert captured["TC"] is not None, "full mode must pass TC"
    assert captured["FC"] is not None, "full mode must pass FC"
    print("[OK] full mode passes both TC and FC")


def test_loss_backward_reaches_optimizer():
    """Prediction MSE must produce gradients on trainable params incl. U-Net denoiser."""
    c = _base_config(output_type="full")
    m = _build(c, DEVICE)
    m.train()
    x_enc, x_mark_enc, dec_inp, x_mark_dec = _dummy_batch(c, DEVICE)
    target = torch.randn(2, c.pred_len, c.c_out, device=DEVICE)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    out = m(x_enc, x_mark_enc, dec_inp, x_mark_dec)
    loss = torch.nn.functional.mse_loss(out, target)
    opt.zero_grad()
    loss.backward()
    # U-Net denoiser must receive gradient (D0.4 trainable + gradient via prediction MSE)
    unet_grads = [p.grad is not None and p.grad.abs().sum().item() > 0
                  for p in m.diffusion_encoder.unet.parameters() if p.requires_grad]
    assert len(unet_grads) > 0 and any(unet_grads), "U-Net denoiser got no gradient"
    # VAE must stay frozen
    vae_frozen = all(not p.requires_grad for p in m.diffusion_encoder.autoencoder.parameters())
    assert vae_frozen, "VAE must be frozen"
    opt.step()
    print("[OK] prediction MSE backprops to U-Net; VAE frozen")


def test_predict_samples():
    """predict_samples returns (samples[B,pred_len,D,S], mean[B,pred_len,D])."""
    c = _base_config(output_type="full", num_samples=3)
    m = _build(c, DEVICE)
    x = _dummy_batch(c, DEVICE)
    samples, mean = m.predict_samples(*x, num_samples=3)
    assert samples.shape == (2, c.pred_len, c.c_out, 3), samples.shape
    assert mean.shape == (2, c.pred_len, c.c_out), mean.shape
    # stochastic sampling should produce variation across S
    var = samples.var(dim=-1).mean().item()
    print(f"[OK] predict_samples shapes ok; across-sample var={var:.3e}")


def test_deterministic_seed():
    """Same seed -> same eval output (determinism check)."""
    c = _base_config(output_type="full")
    m1 = _build(c, DEVICE); m1.eval()
    x = _dummy_batch(c, DEVICE)
    torch.manual_seed(123); o1 = m1(*x)
    m2 = _build(c, DEVICE); m2.eval()
    torch.manual_seed(123); o2 = m2(*x)
    assert torch.allclose(o1, o2, atol=1e-5), "eval not deterministic under same seed"
    print("[OK] deterministic under fixed seed")


def test_no_target_leakage():
    """Model output must not depend on the decoder-input future region.

    The forecast is built only from x_enc. Changing dec_inp (which carries the label/
    future placeholder) must NOT change the prediction - otherwise there is leakage.
    """
    c = _base_config(output_type="full")
    m = _build(c, DEVICE); m.eval()
    x_enc, x_mark_enc, dec_inp, x_mark_dec = _dummy_batch(c, DEVICE)
    torch.manual_seed(7); o1 = m(x_enc, x_mark_enc, dec_inp, x_mark_dec)
    dec_inp2 = dec_inp + 1000.0  # perturb the future/label placeholder drastically
    torch.manual_seed(7); o2 = m(x_enc, x_mark_enc, dec_inp2, x_mark_dec)
    assert torch.allclose(o1, o2, atol=1e-5), "output changed with dec_inp -> TARGET LEAKAGE"
    print("[OK] no target leakage (output independent of dec_inp)")


def test_mae_le_sqrt_mse_invariant():
    """Metric sanity: MAE <= sqrt(MSE) must hold (R7.8 invariant) on any arrays."""
    rng = np.random.default_rng(0)
    for _ in range(100):
        pred = rng.standard_normal(500); true = rng.standard_normal(500)
        mae = np.mean(np.abs(pred - true))
        rmse = np.sqrt(np.mean((pred - true) ** 2))
        assert mae <= rmse + 1e-9, (mae, rmse)
    print("[OK] MAE <= sqrt(MSE) invariant holds")


if __name__ == "__main__":
    tests = [
        test_forward_shape_full,
        test_output_type_routing,
        test_tc_fc_coexist_in_full,
        test_loss_backward_reaches_optimizer,
        test_predict_samples,
        test_deterministic_seed,
        test_no_target_leakage,
        test_mae_le_sqrt_mse_invariant,
    ]
    failed = 0
    for t in tests:
        try:
            print(f"\n=== {t.__name__} ===")
            t()
        except Exception as e:
            failed += 1
            import traceback
            print(f"[FAIL] {t.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{'='*40}\n{len(tests)-failed}/{len(tests)} smoke tests passed")
    sys.exit(1 if failed else 0)
