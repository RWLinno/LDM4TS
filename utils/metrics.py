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
    """
    Compute Continuous Ranked Probability Score (CRPS)
    
    Args:
        samples: Predicted distribution samples, shape [batch_size, num_samples]
        targets: Ground truth values, shape [batch_size]
        
    Returns:
        Mean CRPS value (lower is better)
    """
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
        
    targets = targets.reshape(-1, 1)  # [batch_size, 1]
    
    # Ensure samples have correct shape
    if len(samples.shape) == 3:  # [batch, horizon, samples]
        samples = samples.reshape(-1, samples.shape[-1])  # [batch*horizon, samples]
        targets = targets.reshape(-1, 1)  # [batch*horizon, 1]
    
    # Sort samples for computing CDF
    samples = np.sort(samples, axis=1)
    n_samples = samples.shape[1]
    
    # Compute CDF
    s_cdf = np.arange(1, n_samples + 1) / n_samples
    
    # Compute CRPS
    crps = np.zeros(samples.shape[0])
    for i in range(samples.shape[0]):
        # Heaviside function: 1 if samples[i,j] >= targets[i], 0 otherwise
        heaviside = (samples[i, :] >= targets[i]).astype(float)
        # CRPS formula: integral of (F(y) - H(y - targets))^2 dy
        integrand = (s_cdf - heaviside) ** 2
        # Approximate integral using trapezoidal rule
        widths = np.diff(np.append(samples[i, :], samples[i, -1] + 1e-6))
        crps[i] = np.sum(integrand * widths)
    
    return np.mean(crps)


def QICE(samples, targets, n_bins=10):
    """
    Compute Quantile Interval Coverage Error (QICE)
    
    Args:
        samples: Predicted distribution samples, shape [batch_size, num_samples]
        targets: Ground truth values, shape [batch_size]
        n_bins: Number of quantile intervals
        
    Returns:
        QICE score (lower is better)
    """
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    # Ensure samples have correct shape
    if len(samples.shape) == 3:  # [batch, horizon, samples]
        samples = samples.reshape(-1, samples.shape[-1])  # [batch*horizon, samples]
        targets = targets.reshape(-1)  # [batch*horizon]
    
    # Generate quantile intervals
    quantile_list = np.linspace(0, 100, n_bins + 1)
    
    # Compute quantiles of predicted distributions
    y_pred_quantiles = np.percentile(samples, q=quantile_list, axis=1)  # [n_bins+1, batch_size]
    
    # Determine which quantile interval each target value falls into
    targets = targets.reshape(-1)
    quantile_membership = np.zeros_like(targets, dtype=int)
    
    for i in range(len(targets)):
        # Find which quantile interval contains the target value
        for q in range(n_bins):
            if y_pred_quantiles[q, i] <= targets[i] < y_pred_quantiles[q+1, i]:
                quantile_membership[i] = q
                break
    
    # Calculate coverage of each interval
    bin_counts = np.zeros(n_bins)
    for q in range(n_bins):
        bin_counts[q] = np.sum(quantile_membership == q)
    
    # Normalize to get coverage ratio
    bin_coverage = bin_counts / len(targets)
    
    # Ideal coverage should be equal across all intervals (1/n_bins)
    ideal_coverage = 1.0 / n_bins
    
    # Calculate mean absolute error from ideal coverage
    qice = np.mean(np.abs(bin_coverage - ideal_coverage))
    
    return qice


def probabilistic_metrics(samples, targets):
    """Compute all probabilistic metrics
    
    Args:
        samples: Shape [batch_size, num_samples] or [batch, horizon, num_samples]
        targets: Shape [batch_size] or [batch, horizon]
        
    Returns:
        Dictionary containing CRPS and QICE metrics
    """
    crps_value = CRPS(samples, targets)
    qice_value = QICE(samples, targets)
    
    return {
        'crps': crps_value,
        'qice': qice_value
    }
