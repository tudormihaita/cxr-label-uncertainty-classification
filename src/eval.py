import torch
import numpy as np
from sklearn.metrics import roc_auc_score


def masked_mean(x: torch.Tensor, mask: torch.Tensor):
    # if mask.sum().item() == 0:
    #     return float('nan')
    return x[mask].mean().item()

def binary_entropy(probs, eps=1e-8):
    # probs: torch tensor (N, ) or (N, L)
    p = torch.clamp(probs, eps, 1 - eps)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))

def brier_score(probs: torch.Tensor, labels: torch.Tensor):
    # probs, labels: 1D torch tensors
    if probs.numel() == 0:
        return float('nan')
    return torch.mean((probs - labels) ** 2).item()

def ece_binary(probs, labels, n_bins=10):
    probs  = np.asarray(probs)
    labels = np.asarray(labels).astype(int)
    N = len(probs)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower, upper = bins[i], bins[i+1]
        in_bin = (probs > lower) & (probs <= upper)
        if not np.any(in_bin):
            continue

        p_bin = probs[in_bin]
        y_bin = labels[in_bin]

        conf_bin = p_bin.mean()
        acc_bin  = ((p_bin >= 0.5).astype(int) == y_bin).mean()
        ece += (len(p_bin) / N) * abs(acc_bin - conf_bin)

    return ece

def auroc_binary(probs, labels):
    probs  = np.asarray(probs)
    labels = np.asarray(labels).astype(int)
    if len(np.unique(labels)) < 2:
        return np.nan
    return roc_auc_score(labels, probs)