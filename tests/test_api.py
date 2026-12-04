"""Tests for the high-level API (gravitax.api).

Validates that set_params, get_results, and the BoltzmannResults methods
produce correct output matching standard conventions.
"""

import pytest
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)

from gravitax.api import BoltzmannParams, BoltzmannResults, set_params, get_results, InitialPower
from gravitax.params import CosmologicalParams


class TestSetParams:
    """Tests for set_params and BoltzmannParams."""

    def test_set_params_defaults(self):
        """Default parameters should match Planck 2018 best-fit."""
        pars = set_params()
        assert pars.H0 == 67.36
        assert pars.ombh2 == 0.02237
        assert pars.omch2 == 0.1200
        assert pars.tau == 0.0544
        assert pars.InitPower.ns == 0.9649
        assert pars.InitPower.As == 2.1e-9
        assert pars.nnu == 3.044
        assert pars.lmax == 2500

    def test_set_params_custom(self):
        """Custom parameters should propagate correctly."""
        pars = set_params(H0=70.0, ombh2=0.023, omch2=0.11,
                          tau=0.06, ns=0.97, As=2.5e-9, lmax=3000)
        assert pars.H0 == 70.0
        assert pars.ombh2 == 0.023
        assert pars.omch2 == 0.11
        assert pars.tau == 0.06
        assert pars.InitPower.ns == 0.97
        assert pars.InitPower.As == 2.5e-9
        assert pars.lmax == 3000

    def test_set_cosmology(self):
        """set_cosmology should modify parameters in-place."""
        pars = BoltzmannParams()
        pars.set_cosmology(H0=70.0, ombh2=0.023)
        assert pars.H0 == 70.0
        assert pars.ombh2 == 0.023
        # Unset params should keep defaults
        assert pars.omch2 == 0.1200

    def test_set_for_lmax(self):
        """set_for_lmax should update lmax."""
        pars = BoltzmannParams()
        pars.set_for_lmax(3000, lens_potential_accuracy=1)
        assert pars.lmax == 3000
        assert pars.lens_potential_accuracy == 1

    def test_init_power(self):
        """InitialPower should track set_params values."""
        pars = set_params(ns=0.97, As=2.5e-9, pivot_scalar=0.02, nrun=0.01)
        assert pars.InitPower.ns == 0.97
        assert pars.InitPower.As == 2.5e-9
        assert pars.InitPower.pivot_scalar == 0.02
        assert pars.InitPower.nrun == 0.01

    def test_to_cosmo_params(self):
        """to_cosmo_params should produce the internal dict format."""
        pars = set_params(H0=67.36, ombh2=0.02237, omch2=0.1200,
                          tau=0.0544, ns=0.9649, As=2.1e-9)
        d = pars.to_cosmo_params()
        assert d['omega_b_h2'] == 0.02237
        assert d['omega_c_h2'] == 0.1200
        assert abs(d['h'] - 0.6736) < 1e-10
        assert d['n_s'] == 0.9649
        assert d['A_s'] == 2.1e-9
        assert d['tau_reion'] == 0.0544

    def test_init_power_set_params(self):
        """InitialPower.set_params should update only specified fields."""
        ip = InitialPower()
        ip.set_params(As=3.0e-9)
        assert ip.As == 3.0e-9
        assert ip.ns == 0.9649  # default unchanged


class TestCosmologicalParamsShortNames:
    """Tests for CosmologicalParams.from_short_names."""

    def test_from_short_names_defaults(self):
        """from_short_names with defaults should match CosmologicalParams defaults."""
        p = CosmologicalParams.from_short_names()
        d = CosmologicalParams()
        assert p.omega_b_h2 == d.omega_b_h2
        assert p.omega_c_h2 == d.omega_c_h2
        assert abs(p.h - d.h) < 1e-10
        assert p.n_s == d.n_s
        assert p.A_s == d.A_s

    def test_from_short_names_custom(self):
        """from_short_names should correctly map the standard parameter names."""
        p = CosmologicalParams.from_short_names(H0=70.0, ombh2=0.023, omch2=0.11,
                                                tau=0.06, ns=0.97, As=2.5e-9)
        assert p.omega_b_h2 == 0.023
        assert p.omega_c_h2 == 0.11
        assert abs(p.h - 0.70) < 1e-10
        assert p.n_s == 0.97
        assert p.A_s == 2.5e-9
        assert p.tau_reion == 0.06


@pytest.fixture(scope="module")
def api_results():
    """Run the full high-level pipeline once for all tests in this module."""
    pars = set_params()
    results = get_results(pars)
    return results, pars


class TestGetResults:
    """Tests for get_results and BoltzmannResults."""

    def test_results_type(self, api_results):
        """get_results should return a BoltzmannResults instance."""
        results, _ = api_results
        assert isinstance(results, BoltzmannResults)

    def test_get_cmb_power_spectra_keys(self, api_results):
        """get_cmb_power_spectra should return the expected keys."""
        results, _ = api_results
        spectra = results.get_cmb_power_spectra()
        assert 'unlensed_scalar' in spectra
        assert 'total' in spectra
        assert 'lens_potential' in spectra

    def test_get_cmb_power_spectra_shape(self, api_results):
        """Power spectra arrays should be (lmax+1, 4)."""
        results, pars = api_results
        spectra = results.get_cmb_power_spectra()
        assert spectra['total'].shape == (pars.lmax + 1, 4)
        assert spectra['unlensed_scalar'].shape == (pars.lmax + 1, 4)

    def test_get_cmb_power_spectra_tt_positive(self, api_results):
        """TT spectrum should be positive for ell >= 2."""
        results, _ = api_results
        spectra = results.get_cmb_power_spectra()
        tt = spectra['total'][2:, 0]
        assert np.all(tt > 0), "TT has non-positive values"

    def test_get_cmb_power_spectra_bb_zero(self, api_results):
        """BB should be zero (no tensors or lensing)."""
        results, _ = api_results
        spectra = results.get_cmb_power_spectra()
        assert np.allclose(spectra['total'][:, 2], 0.0)

    def test_get_cmb_power_spectra_spectra_filter(self, api_results):
        """spectra kwarg should filter returned keys."""
        results, _ = api_results
        spectra = results.get_cmb_power_spectra(spectra=['total'])
        assert 'total' in spectra
        assert 'unlensed_scalar' not in spectra


class TestBackgroundMethods:
    """Tests for BoltzmannResults background methods."""

    def test_hubble_parameter_z0(self, api_results):
        """H(z=0) should match H0."""
        results, pars = api_results
        H0 = results.hubble_parameter(0.0)
        assert abs(H0 - pars.H0) / pars.H0 < 0.001


    def test_hubble_parameter_array(self, api_results):
        """H(z) should accept array input."""
        results, _ = api_results
        z_arr = np.array([0.0, 0.5, 1.0])
        H = results.hubble_parameter(z_arr)
        assert len(H) == 3
        assert np.all(H > 0)

    def test_angular_diameter_distance(self, api_results):
        """d_A(z) should be positive and reasonable."""
        results, _ = api_results
        d_A = results.angular_diameter_distance(1.0)
        assert d_A > 0
        # d_A at z=1 for Planck cosmology is ~1700 Mpc
        assert 1500 < d_A < 2000

    def test_angular_diameter_distance_z0(self, api_results):
        """d_A(z=0) should be ~0."""
        results, _ = api_results
        d_A = results.angular_diameter_distance(0.0)
        assert abs(d_A) < 1.0  # should be essentially zero

    def test_comoving_radial_distance(self, api_results):
        """chi(z) should be positive and monotonically increasing."""
        results, _ = api_results
        z_arr = np.array([0.5, 1.0, 2.0])
        chi = results.comoving_radial_distance(z_arr)
        assert np.all(chi > 0)
        assert chi[0] < chi[1] < chi[2]

    def test_conformal_time_z0(self, api_results):
        """eta(z=0) should be eta_0 (conformal age of universe)."""
        results, _ = api_results
        eta0 = results.conformal_time(0.0)
        # eta_0 for Planck 2018 is ~14000 Mpc
        assert 13000 < eta0 < 15000

    def test_sound_horizon(self, api_results):
        """Sound horizon at z_star should be ~145 Mpc."""
        results, _ = api_results
        rs = results.sound_horizon(1090.0)
        assert 130 < rs < 160, f"r_s(z_star) = {rs:.1f} Mpc"


class TestDerivedParams:
    """Tests for get_derived_params."""

    def test_derived_params_keys(self, api_results):
        """get_derived_params should return expected keys."""
        results, _ = api_results
        derived = results.get_derived_params()
        # includes zdrag, cosmomc_theta and the cosmic age.
        expected_keys = {'zstar', 'rstar', 'thetastar', 'zdrag', 'rdrag', 'kd', 'zeq',
                         'cosmomc_theta', 'age'}
        assert expected_keys == set(derived.keys())

    def test_derived_params_zstar(self, api_results):
        """z_star should be ~1090."""
        results, _ = api_results
        derived = results.get_derived_params()
        assert 1080 < derived['zstar'] < 1100

    def test_derived_params_zeq(self, api_results):
        """z_eq should be ~3400."""
        results, _ = api_results
        derived = results.get_derived_params()
        assert 3000 < derived['zeq'] < 4000


