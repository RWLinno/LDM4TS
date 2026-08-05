import numpy as np
import torch


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(true - pred))


def MSE(pred, true):
    return np.mean((true - pred) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((true - pred) / true))


def MSPE(pred, true):
    return np.mean(np.square((true - pred) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe


# Probabilistic Metrics
def CRPS(samples, targets):
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
        
    targets = targets.reshape(-1, 1)
    if len(samples.shape) == 3:
        samples = samples.reshape(-1, samples.shape[-1])
        targets = targets.reshape(-1, 1)
    
    samples = np.sort(samples, axis=1)
    n_samples = samples.shape[1]
    
    s_cdf = np.arange(1, n_samples + 1) / n_samples

    crps = np.zeros(samples.shape[0])
    for i in range(samples.shape[0]):
        heaviside = (samples[i, :] >= targets[i]).astype(float)
        integrand = (s_cdf - heaviside) ** 2
        widths = np.diff(np.append(samples[i, :], samples[i, -1] + 1e-6))
        crps[i] = np.sum(integrand * widths)
    
    return np.mean(crps)


def QICE(samples, targets, n_bins=10):
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    if len(samples.shape) == 3:  # [batch, horizon, samples]
        samples = samples.reshape(-1, samples.shape[-1])  # [batch*horizon, samples]
        targets = targets.reshape(-1)  # [batch*horizon]
    
    quantile_list = np.linspace(0, 100, n_bins + 1)

    y_pred_quantiles = np.percentile(samples, q=quantile_list, axis=1)  # [n_bins+1, batch_size]
    
    targets = targets.reshape(-1)
    quantile_membership = np.zeros_like(targets, dtype=int)
    
    for i in range(len(targets)):
        for q in range(n_bins):
            if y_pred_quantiles[q, i] <= targets[i] < y_pred_quantiles[q+1, i]:
                quantile_membership[i] = q
                break
    
    bin_counts = np.zeros(n_bins)
    for q in range(n_bins):
        bin_counts[q] = np.sum(quantile_membership == q)
    
    bin_coverage = bin_counts / len(targets)

    ideal_coverage = 1.0 / n_bins
    
    qice = np.mean(np.abs(bin_coverage - ideal_coverage))
    
    return qice


def _to_np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x


def coverage_width(samples, targets, alpha=0.1):
    """Prediction-interval coverage (PICP) and mean interval width (MPIW) at level 1-alpha.
    samples: [..., S]; targets broadcastable to [...]. (R7.11)"""
    samples = _to_np(samples); targets = _to_np(targets)
    S = samples.shape[-1]
    flat = samples.reshape(-1, S); tgt = targets.reshape(-1)
    lo = np.percentile(flat, 100 * (alpha / 2), axis=1)
    hi = np.percentile(flat, 100 * (1 - alpha / 2), axis=1)
    covered = ((tgt >= lo) & (tgt <= hi)).mean()
    width = (hi - lo).mean()
    return float(covered), float(width)


def reliability(samples, targets, levels=(0.1, 0.25, 0.5, 0.75, 0.9)):
    """Empirical coverage of central quantile levels for a reliability diagram. (R3.3/R7.11)
    Returns dict {nominal: empirical}."""
    samples = _to_np(samples); targets = _to_np(targets)
    S = samples.shape[-1]
    flat = samples.reshape(-1, S); tgt = targets.reshape(-1)
    out = {}
    for q in levels:
        thr = np.percentile(flat, 100 * q, axis=1)
        out[float(q)] = float((tgt <= thr).mean())  # P(y <= q-quantile) should ~= q
    return out


def gaussian_nll(samples, targets, eps=1e-6):
    """NLL under a Gaussian fit to the sample mean/std (empirical). (R7.11)"""
    samples = _to_np(samples); targets = _to_np(targets)
    S = samples.shape[-1]
    flat = samples.reshape(-1, S); tgt = targets.reshape(-1)
    mu = flat.mean(axis=1); sigma = flat.std(axis=1) + eps
    nll = 0.5 * np.log(2 * np.pi * sigma ** 2) + (tgt - mu) ** 2 / (2 * sigma ** 2)
    return float(nll.mean())


def probabilistic_metrics(samples, targets):
    """Full probabilistic evaluation (R3.2/R3.3/R7.11): CRPS, QICE, coverage/width at 90%,
    reliability diagram points, and Gaussian NLL."""
    cov, width = coverage_width(samples, targets, alpha=0.1)
    return {
        'crps': CRPS(samples, targets),
        'qice': QICE(samples, targets),
        'picp_90': cov,
        'mpiw_90': width,
        'reliability': reliability(samples, targets),
        'nll': gaussian_nll(samples, targets),
    }
