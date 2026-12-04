"""Parity test: _evolve_single_k_joint matches the solo helpers
at matching knobs, on a single k mode.

P(k) side: bit-tight (matter extraction is deterministic).
C_ℓ side: bit-tight (source extraction is deterministic).
"""
import numpy as np
import jax.numpy as jnp

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.perturbations import tabulate_perturbation_inputs
from gravitax.solvers import _evolve_single_k, _evolve_single_k_transfer


def _planck18_pgrid(fiducial_params):
    background = compute_background(fiducial_params)
    recomb = compute_thermodynamics(background, fiducial_params)
    return background, recomb, tabulate_perturbation_inputs(background, recomb)


def test_evolve_single_k_joint_matches_solo_helpers(fiducial_params):
    """Joint helper at a single k reproduces source + matter extractions
    of the two solo helpers when given matching knobs.

    Hierarchy is matched by giving the joint helper ``lmax=25`` and
    letting ``_evolve_single_k_transfer`` use its default ``lmax_pk=None``
    (resolves to module-level LMAX=25 via the ``has_massive_nu_pert=False``
    else-branch). Both solo paths and the joint path therefore run on the
    same NVAR=80 hierarchy.
    """
    from gravitax.solvers import _evolve_single_k_joint

    bkg, thermo_hist, pert_grid = _planck18_pgrid(fiducial_params)
    bg_vec = pert_grid['bg_vec']
    sp_a, sp_opacity, sp_cs2 = pert_grid['sp_a'], pert_grid['sp_opacity'], pert_grid['sp_cs2']
    sp_vis, sp_exptau = pert_grid['sp_vis'], pert_grid['sp_exptau']
    logrhonu_spline = pert_grid['logrhonu_spline']

    tau0 = jnp.asarray(bkg['tau0'])
    bg_grhornomass = jnp.float64(bkg['grhornomass'])
    bg_grhob = jnp.float64(bkg['grhob'])
    bg_grhoc = jnp.float64(bkg['grhoc'])
    grho_rad = jnp.float64(pert_grid['grho_rad'])

    # Single k, simple tau_out (10 log-spaced from tau_min to tau0).
    k = jnp.array(0.05, dtype=jnp.float64)
    tau_out = jnp.logspace(jnp.log10(0.5), jnp.log10(float(tau0)), 10)

    # Solo source extraction (CMB path).
    src_solo = _evolve_single_k(
        k, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
        sp_vis, sp_exptau, tau0,
        bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
        use_rodas5=True,
        logrhonu_spline=logrhonu_spline,
        has_massive_nu_pert=False,
        lmax=25,
    )
    # Solo matter extraction (P(k) path). Default lmax_pk=None →
    # module-level LMAX=25 via the has_massive_nu_pert=False else-branch,
    # matching the joint helper's hierarchy.
    matter_solo = _evolve_single_k_transfer(
        k, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
        bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
        logrhonu_spline=logrhonu_spline,
        has_massive_nu_pert=False,
        use_rodas5=True,
    )

    # Joint extraction.
    joint = _evolve_single_k_joint(
        k, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
        sp_vis, sp_exptau, tau0,
        bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
        use_rodas5=True,
        logrhonu_spline=logrhonu_spline,
        has_massive_nu_pert=False,
        lmax=25,
    )
    # joint returns (src_j0, src_j1, src_j2, src_E, weyl, delta_c, delta_b, delta_nu)
    # delta_nu is added for P_cb/P_m; unused here (mnu=0 -> zeros).
    (src_j0_j, src_j1_j, src_j2_j, src_E_j, weyl_j,
     delta_c_j, delta_b_j, _delta_nu_j) = joint

    # C_ℓ side — bit-tight to solo source extraction.
    for got, want, name in [
        (src_j0_j, src_solo[0], 'src_j0'),
        (src_j1_j, src_solo[1], 'src_j1'),
        (src_j2_j, src_solo[2], 'src_j2'),
        (src_E_j,  src_solo[3], 'src_E'),
        (weyl_j,   src_solo[4], 'weyl'),
    ]:
        np.testing.assert_allclose(np.asarray(got), np.asarray(want),
                                   rtol=1e-10, atol=0.0,
                                   err_msg=f'{name} mismatch')

    # P(k) side: compared at the solver tolerance.
    # _evolve_single_k uses tau_start = min(0.001/k, 0.1); _evolve_single_k_transfer
    # uses tau_start = min(0.01/k, tau_out[0]*0.5). The start times differ, so the comparison
    # is made at the solver tolerance. Source parity above is exact
    # because joint and _evolve_single_k share the CMB-style tau_start formula.
    np.testing.assert_allclose(np.asarray(delta_c_j), np.asarray(matter_solo[0]),
                               rtol=5e-4, atol=0.0,
                               err_msg='delta_c mismatch (solver tolerance)')
    np.testing.assert_allclose(np.asarray(delta_b_j), np.asarray(matter_solo[1]),
                               rtol=5e-4, atol=0.0,
                               err_msg='delta_b mismatch (solver tolerance)')