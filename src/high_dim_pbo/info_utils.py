import torch
from botorch.utils.sampling import draw_sobol_samples

def _normalize(x):
    return x / torch.linalg.norm(x, dim=-1, keepdim=True)


def check_pair(new_x, d, tol_angle=0.18):
    """Ángulo (radianes) entre los dos puntos del par, tras normalizarlos."""
    pair = new_x.reshape(-1, d)
    if pair.shape[0] != 2:
        raise ValueError(f"Se esperaban 2 puntos, hay {pair.shape[0]} (forma {tuple(new_x.shape)})")
    u1, u2 = _normalize(pair[0]), _normalize(pair[1])
    # 2*asin(||u1-u2||/2) es más estable que acos cuando el ángulo es pequeño
    angle = 2 * torch.asin(torch.clamp(torch.linalg.norm(u1 - u2) / 2, max=1.0))
    return angle.item(), angle.item() > tol_angle


def random_pair_baseline(bounds, n=1000, on_sphere=True):
    d = bounds.shape[-1]
    kw = dict(dtype=bounds.dtype, device=bounds.device)
    if on_sphere:
        a, b = torch.randn(n, d, **kw), torch.randn(n, d, **kw)
    else:
        lb, ub = bounds[0], bounds[1]
        a = lb + (ub - lb) * torch.rand(n, d, **kw)
        b = lb + (ub - lb) * torch.rand(n, d, **kw)
    a, b = _normalize(a), _normalize(b)
    return 2 * torch.asin(torch.clamp(torch.linalg.norm(a - b, dim=1) / 2, max=1.0))


def compute_norm_stats(model, bounds, n_ref=1024):
    with torch.no_grad():
        X_ref = draw_sobol_samples(bounds=bounds, n=n_ref, q=1).squeeze(1)
        mu_ref = model.posterior(X_ref).mean.squeeze(-1)
        lo = torch.quantile(mu_ref, 0.05)   # cuantiles: más robusto que min/max
        hi = torch.quantile(mu_ref, 0.95)
        scale = (hi - lo).clamp_min(1e-6)
    return lo, scale