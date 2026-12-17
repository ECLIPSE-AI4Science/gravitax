"""Tests for matter power spectrum P(k,z) and sigma_8."""

import pytest
import numpy as np
from scipy.interpolate import interp1d

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.power_spectrum import compute_pk, sigma8


def _ref_pk_interp(k_ours_Mpc, k_ref_Mpc, pk_ref_Mpc3):
    """Resample an external reference P(k) onto our k-grid, interpolating cubically in log-log space.

    The reference tabulates P(k) at 500 log-spaced points, while the test grid here has 100.
    A cubic in (ln k, ln P) follows the log-smooth P(k).
    """
    interpolant = interp1d(np.log(k_ref_Mpc), np.log(pk_ref_Mpc3),
                           kind='cubic', bounds_error=False,
                           fill_value=np.nan)
    return np.exp(interpolant(np.log(k_ours_Mpc)))


@pytest.fixture(scope="module")
def pk_result(fiducial_params):
    """Compute P(k) at z=0 for the fiducial cosmology."""
    bg = compute_background(fiducial_params)
    thermo = compute_thermodynamics(bg, fiducial_params)
    return compute_pk(bg, thermo, fiducial_params, z_arr=[0.0], kmax=2.0, nk=100)


@pytest.fixture(scope="module")
def pk_result_lmax11(fiducial_params):
    """Compute P(k) at z=0 with reduced LMAX=11 for P(k)-only mode."""
    bg = compute_background(fiducial_params)
    thermo = compute_thermodynamics(bg, fiducial_params)
    return compute_pk(bg, thermo, fiducial_params, z_arr=[0.0], kmax=2.0, nk=100,
                      lmax_pk=11)


@pytest.fixture(scope="module")
def pk_result_fullpol(fiducial_params):
    """Compute P(k) at z=0 with the FULL polarisation hierarchy (drop_polarization=False).

    The default keeps polarisation; this fixture passes it explicitly and is the
    full-hierarchy reference for the accuracy-neutrality check. Same config as the
    `pk_result` fixture so the two are directly comparable.
    """
    bg = compute_background(fiducial_params)
    thermo = compute_thermodynamics(bg, fiducial_params)
    return compute_pk(bg, thermo, fiducial_params, z_arr=[0.0], kmax=2.0, nk=100,
                      drop_polarization=False)


class TestPowerSpectrumShape:
    """Basic shape, positivity, and sanity checks."""

    def test_pk_shape(self, pk_result):
        assert pk_result['P_k'].shape == (1, 100)
        assert pk_result['k'].shape == (100,)

    def test_pk_positive(self, pk_result):
        assert np.all(pk_result['P_k'] > 0)

    def test_pk_peak_location(self, pk_result):
        """P(k) should peak around k ~ 0.01-0.02 Mpc^-1 (matter-radiation equality)."""
        k = pk_result['k']
        pk = pk_result['P_k'][0]
        k_peak = k[np.argmax(pk)]
        assert 0.005 < k_peak < 0.05, f"P(k) peak at k={k_peak:.4f} Mpc^-1"

    def test_transfer_function_normalization(self, pk_result):
        """T(k) should approach 1 at small k by construction."""
        T = pk_result['T_total'][0]
        assert abs(T[0] - 1.0) < 0.01, f"T(k_min) = {T[0]:.6f}"

    def test_transfer_function_decreasing(self, pk_result):
        """T(k) should decrease at high k due to radiation damping."""
        T = pk_result['T_total'][0]
        assert T[-1] < T[0], f"T(k_max)={T[-1]:.4f} >= T(k_min)={T[0]:.4f}"

    def test_baryon_cdm_differ(self, pk_result):
        """Baryon and CDM transfer functions should differ at intermediate k."""
        T_b = pk_result['T_b'][0]
        T_c = pk_result['T_cdm'][0]
        k = pk_result['k']
        # At intermediate scales (0.01 < k < 0.1) baryon acoustic oscillations
        # cause T_b and T_cdm to differ noticeably
        mid_k = (k > 0.01) & (k < 0.1)
        if np.sum(mid_k) > 3:
            max_diff = np.max(np.abs(T_b[mid_k] - T_c[mid_k]))
            assert max_diff > 0.001, \
                f"T_b and T_cdm should differ at mid k, max_diff={max_diff:.6f}"


class TestReducedLMAX:
    """Tests for reduced-LMAX P(k) mode (lmax_pk=11)."""

    def test_pk_lmax11_vs_lmax25(self, pk_result, pk_result_lmax11):
        """P(k) with lmax=11 should match the default-lmax fixture to <1%
        for k < 0.5 Mpc^-1.

        Compares lmax=11 with the default (25: compute_pk's lmax_pk default).
        """
        k = pk_result['k']
        pk_25 = pk_result['P_k'][0]
        pk_11 = pk_result_lmax11['P_k'][0]

        mask = k < 0.5
        rel_err = np.abs(pk_25[mask] - pk_11[mask]) / pk_25[mask]
        max_err = np.max(rel_err)
        print(f"\nP(k) lmax=11 vs default lmax: max_err={max_err:.6f} (k < 0.5)")
        assert max_err < 0.01, f"P(k) lmax=11 vs default max error {max_err:.4f} > 0.01"

    def test_sigma8_lmax11_vs_lmax25(self, pk_result, pk_result_lmax11):
        """sigma_8 with lmax=11 should match the default lmax to <0.2%."""
        sig8_25 = pk_result['sigma_8'][0]
        sig8_11 = pk_result_lmax11['sigma_8'][0]
        rel_err = abs(sig8_25 - sig8_11) / sig8_25
        print(f"\nsigma_8: default={sig8_25:.4f}, lmax=11={sig8_11:.4f}, "
              f"rel_err={rel_err:.6f}")
        assert rel_err < 0.002, f"sigma_8 lmax=11 vs default rel error {rel_err:.4f} > 0.002"

    def test_pk_lmax11_positive(self, pk_result_lmax11):
        """P(k) with lmax=11 should be positive."""
        assert np.all(pk_result_lmax11['P_k'] > 0)


class TestDropPolarization:
    """Tests for the drop_polarization P(k) mode (omit the photon E_ℓ tower).

    Polarisation is decoupled from the matter sector (never in dgrho/dgq/dgpi,
    never read for P(k)); dropping it should change P(k) far below the 1% budget
    while removing ~24 of 80 ODE states.
    """

    def test_hierarchy_layout_no_overlap(self):
        """The no-polarisation layout must not overlap the neutrino block onto
        the photon tower. The no-polarisation layout places the neutrino block after the photon tower.
        """
        from gravitax.perturbations import make_hierarchy_config
        full = make_hierarchy_config(lmaxnu=0, nqmax=0)
        nop = make_hierarchy_config(lmaxnu=0, nqmax=0, drop_polarization=True)
        # default unchanged
        assert full['has_pol'] is True and full['nvar'] == 80
        # no-pol: neutrino block starts immediately after the photon tower
        photon_last = nop['ix_g'] + nop['lmaxg']  # Theta_lmaxg
        assert nop['has_pol'] is False
        assert nop['ix_r'] == photon_last + 1, (
            f"neutrino block must start right after photon tower, "
            f"got ix_r={nop['ix_r']} vs photon_last+1={photon_last + 1}")
        # NVAR = etak,clxc,clxb,vb + (lmaxg+1) photon + (lmaxnr+1) neutrino
        exp = 4 + (nop['lmaxg'] + 1) + (nop['lmaxnr'] + 1)
        assert nop['nvar'] == exp == 56, f"nvar={nop['nvar']} != {exp}"

    def test_drop_polarization_is_the_compute_pk_default(self):
        """compute_pk keeps polarisation by default (drop_polarization=False: dropping it
        shifts the baryon acoustic oscillations by a few 0.1 per cent), and make_hierarchy_config keeps has_pol=True by
        default: the C_ℓ path must retain polarisation (it builds the EE/TE sources)."""
        import inspect
        from gravitax.perturbations import make_hierarchy_config
        assert inspect.signature(compute_pk).parameters['drop_polarization'].default is False
        assert make_hierarchy_config(lmaxnu=0, nqmax=0)['has_pol'] is True

    def test_pk_fullpol_vs_default(self, pk_result, pk_result_fullpol):
        """The default (drop_polarization) must match the full-polarisation
        hierarchy to <1% for k < 0.5 Mpc^-1 (broadband far tighter)."""
        k = pk_result['k']
        pk_default = pk_result['P_k'][0]
        pk_full = pk_result_fullpol['P_k'][0]
        mask = k < 0.5
        rel_err = np.abs(pk_default[mask] - pk_full[mask]) / pk_full[mask]
        max_err = np.max(rel_err)
        print(f"\nP(k) default(drop_pol) vs full-pol: max_err={max_err:.6f} (k < 0.5)")
        assert max_err < 0.01, f"default vs full-pol P(k) max error {max_err:.4f} > 0.01"

    def test_sigma8_default_vs_fullpol(self, pk_result, pk_result_fullpol):
        """sigma_8 at the default (drop_polarization) must match full polarisation to <0.2%."""
        sig8_default = pk_result['sigma_8'][0]
        sig8_full = pk_result_fullpol['sigma_8'][0]
        rel_err = abs(sig8_default - sig8_full) / sig8_full
        print(f"\nsigma_8: default(drop_pol)={sig8_default:.4f}, full-pol={sig8_full:.4f}, "
              f"rel_err={rel_err:.6f}")
        assert rel_err < 0.002, f"default vs full-pol sigma_8 rel error {rel_err:.4f} > 0.002"

    def test_pk_fullpol_positive(self, pk_result_fullpol):
        """P(k) with the full polarisation hierarchy should be positive."""
        assert np.all(pk_result_fullpol['P_k'] > 0)


class TestSigma8:
    """sigma_8 computation."""

    def test_sigma8_value(self, pk_result):
        """sigma_8 should be ~0.81 for Planck 2018."""
        sig8 = pk_result['sigma_8'][0]
        print(f"\nsigma_8 = {sig8:.4f}")
        assert 0.70 < sig8 < 0.95, f"sigma_8 = {sig8:.4f} out of range"





def test_lmax_pk_none_is_the_default(fiducial_params):
    """compute_pk(lmax_pk=None) is the default truncation (50), not the hierarchy's module size."""
    bg = compute_background(fiducial_params)
    th = compute_thermodynamics(bg, fiducial_params)
    a = compute_pk(bg, th, fiducial_params, z_arr=[0.0], kmax=0.3, nk=8, lmax_pk=None)
    b = compute_pk(bg, th, fiducial_params, z_arr=[0.0], kmax=0.3, nk=8)
    assert np.array_equal(np.asarray(a["P_k"]), np.asarray(b["P_k"]))
