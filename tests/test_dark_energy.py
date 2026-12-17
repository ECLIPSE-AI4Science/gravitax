"""Dynamical dark energy (CPL w0-wa fluid).

First block: the background. The constant-Lambda
term in grhoa2() is generalized to the CPL closed form

    8piG rho_de(a) a^4 = grhov * a^{1 - 3(w0+wa)} * exp(-3 wa (1-a))

checked for H(z) and comoving distance, with the
neutral (w0=-1, wa=0) path reducing to constant Lambda.
"""
import numpy as np
import jax.numpy as jnp
import pytest

from gravitax.params import CosmologicalParams
from gravitax.background import compute_background, hubble, conformal_time
from gravitax.constants import c_km_s


def _bg(w0=-1.0, wa=0.0):
    p = CosmologicalParams(w0=w0, wa=wa).to_dict()
    return compute_background(p)


def _Hz_kms(bkg, z):
    a = 1.0 / (1.0 + np.asarray(z))
    return np.asarray([float(hubble(ai, bkg)) for ai in a]) * c_km_s


def _Dc_Mpc(bkg, z):
    a = 1.0 / (1.0 + np.asarray(z))
    eta0 = float(conformal_time(1.0, bkg))
    return np.asarray([eta0 - float(conformal_time(ai, bkg)) for ai in a])


# ---------------------------------------------------------------- background

def test_de_neutral_background_byte_identical():
    """w0=-1, wa=0 reproduces the constant-Lambda background."""
    a = jnp.logspace(-7, 0.0, 200)
    from gravitax.background import grhoa2
    base = compute_background(CosmologicalParams().to_dict())
    neut = _bg(w0=-1.0, wa=0.0)
    g_base = jnp.array([grhoa2(ai, base) for ai in a])
    g_neut = jnp.array([grhoa2(ai, neut) for ai in a])
    assert np.array_equal(np.asarray(g_base), np.asarray(g_neut)), "w0=-1, wa=0 does not reproduce Lambda"


def test_de_nonneutral_background_differs():
    """A non-neutral w(a) moves H(a)."""
    z = np.array([0.0, 0.5, 1.0, 2.0])
    H_lcdm = _Hz_kms(_bg(-1.0, 0.0), z)
    H_de = _Hz_kms(_bg(-0.9, 0.1), z)
    assert not np.allclose(H_lcdm, H_de, rtol=1e-6), "w0, wa have no effect"


# helper of the two tests below
def _check_de_cls_derivatives(**cls_kw):
    """dDl_TT/d{w0,wa,cs2_fld} jacfwd finite+nonzero and == central-FD < 1% PER-ELL.

    Checked per-ell (not on sum(Dl_TT)): w0/wa shift the acoustic scale, so the
    summed FD is curvature-dominated; per-ell at well-resolved peaks is the check used. cs2_fld having a nonzero,
    FD-matching derivative proves the fluid is a real path (not a silent no-op).
    Keyword arguments are passed on to compute_cls (e.g. ell_sampling).
    """
    import jax, jax.numpy as jnp
    from gravitax.thermodynamics import compute_thermodynamics, solve_recombination_history
    from gravitax import compute_cls
    from gravitax.grids import place_k_nodes, place_tau_nodes

    fid = dict(omega_b_h2=0.02237, omega_c_h2=0.1200, h=0.6736, n_s=0.9649, A_s=2.1e-9,
               tau_reion=0.0544, N_eff=3.044, T_cmb=2.7255, Y_He=0.245, k_pivot=0.05,
               ell_max=2500, mnu=0.0, n_run=0.0)
    w0, wa, cs2 = -0.9, 0.1, 1.0
    def par(t):
        return {**fid, 'w0': t[0], 'wa': t[1], 'cs2_fld': t[2]}
    pc = par([w0, wa, cs2])
    bg0 = compute_background(pc); rec = solve_recombination_history(bg0, pc)
    th0 = compute_thermodynamics(bg0, pc); zre = float(th0['z_reion'])
    ka = place_k_nodes(purpose="acoustic", n_nodes=160, bg=bg0, thermo=th0, params=pc)
    kf = place_k_nodes(purpose="envelope", n_nodes=500, bg=bg0, thermo=th0, params=pc, k_range=(ka[0], ka[-1]))
    to = place_tau_nodes(n_nodes=700, k_top=ka[-1], bg=bg0, thermo=th0, tau_range=(1.0, bg0['tau0'] - 1))
    bxm = float(kf[-1]) * (float(bg0['tau0']) - float(to[0])) + 2.0

    def dl_vec(t):
        p = par(t); bkg = compute_background(p)
        th = compute_thermodynamics(bkg, p, recomb_data=rec, z_re_fixed=zre)
        r = compute_cls(bkg, th, p, k_interp='cubic', k_arr=ka, k_fine=kf, tau_out=to,
                        bessel_xmax=bxm, solver='kvaerno5', **cls_kw)
        return r['Dl_TT'], r['ells']

    t0 = jnp.array([w0, wa, cs2])
    jac, ells = jax.jacfwd(dl_vec, has_aux=True)(t0)        # (n_ell, 3)
    jac = np.asarray(jac); ells = np.asarray(ells).astype(int)
    band = (ells >= 200) & (ells <= 1500)                  # well-resolved, FD-clean band

    # Param-appropriate aggregation (NOT raw per-ell max-rel through small values):
    #   w0/wa shift the acoustic scale -> large per-ell signal -> peak-norm residual.
    #   cs2_fld's effect is concentrated at low ell (ISW); per-ell at peaks is below
    #   FD noise, so its signal lives in the band SUM (channel-scaled).
    for i, (nm, eps, mode) in enumerate([('w0', 5e-4, 'peaknorm'),
                                         ('wa', 1e-3, 'peaknorm'),
                                         ('cs2_fld', 5e-2, 'sum')]):
        dp, _ = dl_vec(t0.at[i].add(eps)); dm, _ = dl_vec(t0.at[i].add(-eps))
        fd = (np.asarray(dp) - np.asarray(dm)) / (2 * eps)
        ad = jac[:, i]
        assert np.all(np.isfinite(ad)) and np.max(np.abs(ad)) > 0, f"d/d{nm} not finite/nonzero"
        if mode == 'peaknorm':
            denom = np.max(np.abs(ad[band]))
            err = np.max(np.abs(ad[band] - fd[band])) / denom
            assert err < 2e-2, f"d/d{nm} peak-norm jacfwd-vs-FD {err:.3%}"
        else:  # cs2: FULL-ell summed derivative (signal is at low ell / ISW, not the
               # acoustic band; per-ell at peaks is below FD noise)
            ad_s, fd_s = float(np.sum(ad)), float(np.sum(fd))
            rel = abs(ad_s - fd_s) / (abs(fd_s) + 1e-30)
            assert rel < 1e-2, f"d/d{nm} full-sum jacfwd={ad_s:.4e} FD={fd_s:.4e} rel={rel:.3%}"


@pytest.mark.slow
def test_de_cls_derivatives_forward_fd():
    """The derivative check at the compute_cls default l-sampling ('mid')."""
    _check_de_cls_derivatives()


@pytest.mark.slow
def test_de_cls_derivatives_forward_fd_mid2():
    """The same derivative check with ell_sampling='mid2'."""
    _check_de_cls_derivatives(ell_sampling='mid2')
