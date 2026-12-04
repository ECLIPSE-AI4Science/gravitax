"""Cosmology sampling: the Planck 2018 fiducial and Latin-hypercube generators, with a hash of a sampled batch."""
import hashlib
import json

import numpy as np

from scipy.stats import qmc

#: The six sampled parameters, in sampling order.
COSMO_KEYS = ('omega_b_h2', 'omega_c_h2', 'h', 'n_s', 'A_s', 'tau_reion')


def sample_cosmologies(n, seed=42, n_sigma=2.0):
    """A batch of sampled cosmologies."""
    d = lhs_cosmologies(n=n, seed=seed, n_sigma=n_sigma)
    return [{k: float(np.asarray(d[k])[i]) for k in COSMO_KEYS} for i in range(n)]


def cosmologies_sha256(cosmos):
    """A hash of the sampled batch."""
    canon = json.dumps([{k: float(c[k]) for k in COSMO_KEYS} for c in cosmos],
                       sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canon.encode('utf-8')).hexdigest()


# Planck 2018 best-fit values and their 1-sigma widths for the six sampled
# parameters (TT,TE,EE+lowE+lensing column of table 2 in arXiv:1807.06209).
_P18_CENTRES = {'A_s': 2.1e-9, 'h': 0.6736, 'n_s': 0.9649, 'omega_b_h2': 0.02237, 'omega_c_h2': 0.1200, 'tau_reion': 0.0544}
_P18_WIDTHS = {'A_s': 0.03e-9, 'h': 0.0054, 'n_s': 0.0042, 'omega_b_h2': 0.00015, 'omega_c_h2': 0.0012, 'tau_reion': 0.0073}
# name -> (centre, width), in the sampling order COSMO_KEYS (the Latin-hypercube columns follow it)
_PLANCK18_MEAN_SIGMA = {name: (_P18_CENTRES[name], _P18_WIDTHS[name]) for name in COSMO_KEYS}

# Held-fixed values for the rest of the cosmology (mnu=0 mode)
_PLANCK18_FIXED = {
    'mnu':      0.0,
    'nnu':      3.044,
    'YHe':      0.245,
    'TCMB':     2.7255,
    'k_pivot':  0.05,
    'ell_max':  2500,
    'n_run':    0.0,
}


def planck18_fiducial():
    """Return the Planck18 fiducial cosmology as a single dict.

    Same key conventions as gravitax/api.py:to_cosmo_params(). It is the centre of the LHS box.
    """
    out = {k: m for k, (m, _) in _PLANCK18_MEAN_SIGMA.items()}
    out.update(_PLANCK18_FIXED)
    return out


def lhs_cosmologies(n=8, seed=42, n_sigma=2.0):
    """Latin hypercube of n cosmologies sampled from ±n_sigma Planck18.

    Parameters
    ----------
    n : int
        Number of samples.
    seed : int
        scipy.stats.qmc seed; default 42 for reproducibility.
    n_sigma : float
        Width of the box around Planck18 mean, in units of 1σ. Default 2.0.

    Returns
    -------
    dict[str, np.ndarray]
        Keys: 6 sampled (omega_b_h2, omega_c_h2, h, n_s, A_s, tau_reion)
              + 7 fixed (mnu, nnu, YHe, TCMB, k_pivot, ell_max, n_run, broadcast
              to shape (n) for vmap-friendliness).
        Each value has shape (n) and dtype float64 except ell_max (int).
    """
    keys = list(_PLANCK18_MEAN_SIGMA.keys())
    d = len(keys)

    sampler = qmc.LatinHypercube(d=d, seed=seed)
    # Draw max(n, 8) points and keep the first n.
    n_full = max(n, 8)
    u = sampler.random(n=n_full)  # uniform in [0, 1)^d, shape (n_full, d)

    out = {}
    for j, k in enumerate(keys):
        mean, sigma = _PLANCK18_MEAN_SIGMA[k]
        lo = mean - n_sigma * sigma
        hi = mean + n_sigma * sigma
        full = lo + u[:, j] * (hi - lo)
        out[k] = np.asarray(full[:n], dtype=np.float64)

    for k, v in _PLANCK18_FIXED.items():
        if k == 'ell_max':
            out[k] = np.full(n, v, dtype=np.int64)
        else:
            out[k] = np.full(n, v, dtype=np.float64)

    return out


# The generators above use the constructor-style names TCMB, YHe and nnu; the pipeline reads T_cmb, Y_He and N_eff.
_KEY_ALIAS = {
    'TCMB': 'T_cmb',
    'YHe': 'Y_He',
    'nnu': 'N_eff',
}


def _normalize_theta(theta):
    """Add the pipeline's key names next to the constructor-style ones (TCMB, YHe, nnu); other keys pass unchanged."""
    out = dict(theta)
    for src, dst in _KEY_ALIAS.items():
        if src in out and dst not in out:
            out[dst] = out[src]
    return out
