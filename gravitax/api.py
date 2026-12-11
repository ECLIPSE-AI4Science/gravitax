"""User-facing interface of the gravitax solver, built around a parameter object.

Typical use::

    import gravitax
    pars = gravitax.set_params(H0=67.36, ombh2=0.02237, omch2=0.1200,
                                tau=0.0544, ns=0.9649, As=2.1e-9)
    results = gravitax.get_results(pars)
    cls = results.get_cmb_power_spectra(CMB_unit='muK')
"""

import numpy as np
import jax.numpy as jnp

from gravitax.background import (
    compute_background, hubble, conformal_time, sound_horizon, age_Gyr,
)
from gravitax.theta_inversion import cosmomc_theta as _acoustic_theta
from gravitax.theta_inversion import shoot_H0_from_theta_s as _shoot_H0_from_theta_s
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls
from gravitax.lensing import compute_lensed_cls
from gravitax.constants import c_km_s

# Multipoles above lmax of the unlensed spectra that get_results computes when it lenses (the lensed spectra up to lmax
# then agree with a larger margin to better than 0.1 of the cosmic-variance error per multipole).
LENS_MARGIN = 1000


def _scale_factor(z):
    """Scale factor a = 1 / (1 + z) for a redshift (float or array)."""
    return 1.0 / (1 + z)


def _map_over_scale_factors(z, func):
    """Apply func to a = 1/(1+z) for every entry of z.

    Several entries give an array; a single entry gives a plain float.
    """
    a_values = _scale_factor(np.atleast_1d(np.asarray(z, dtype=np.float64)))
    values = np.array([func(a_i) for a_i in a_values])
    return values if len(values) > 1 else float(values[0])


class InitialPower:
    """Initial power spectrum parameters."""

    def __init__(self):
        self.As = 2.1e-9
        self.ns = 0.9649
        self.r = 0.0
        self.nt = None          # tensor tilt (None -> -r/8 consistency)
        self.nrun = 0.0
        self.pivot_scalar = 0.05
        self.pivot_tensor = 0.05

    def set_params(self, As=None, ns=None, r=None, nrun=None,
                   pivot_scalar=None, pivot_tensor=None, nt=None):
        if As is not None:
            self.As = As
        if ns is not None:
            self.ns = ns
        if r is not None:
            self.r = r
        if nt is not None:
            self.nt = nt
        if nrun is not None:
            self.nrun = nrun
        if pivot_scalar is not None:
            self.pivot_scalar = pivot_scalar
        if pivot_tensor is not None:
            self.pivot_tensor = pivot_tensor


class BoltzmannParams:
    """Cosmological parameters container."""

    def __init__(self):
        self.H0 = 67.36
        # Optional acoustic-scale input, held here as 100*theta_s (about 1.04): set_cosmology and set_params
        # take the bare theta_s (about 0.0104) and multiply it by 100. If it is set (not None), get_results solves for
        # H0 from it with the differentiable shoot. None means H0 is used as given, which is the default
        # path. It excludes an H0 input.
        self.cosmomc_theta = None
        self.ombh2 = 0.02237
        self.omch2 = 0.1200
        self.tau = 0.0544
        self.mnu = 0.0
        self.nnu = 3.044
        self.YHe = 0.245
        self.TCMB = 2.7255
        self.num_massive_neutrinos = 1
        self.neutrino_hierarchy = 'degenerate'
        self.omk = 0.0

        # Opt-in extension params (neutral defaults).
        self.w0 = -1.0                   # CPL dark energy
        self.wa = 0.0
        self.cs2_fld = 1.0               # DE sound speed^2
        self.dark_energy_model = 'fluid'  # 'fluid'
        self.delta_zrei = 0.5            # reionization width
        self.helium_redshift = 3.5       # HeII reionization redshift
        self.helium_delta_redshift = 0.4  # HeII reionization width
        self.reion_exponent = 1.5        # reionization exponent
        # Reionization input switch.
        # True (default) = input tau, infer z_re;
        # False = input z_reion, infer tau. z_reion None = derive from tau.
        self.input_tau_reion = True
        self.z_reion = None              # reionization midpoint z (redshift input)
        self.nonlinear = False           # nonlinear P(k) model of compute_pk: False, 'hmcode2020' or 'hmcode2016'

        self.InitPower = InitialPower()

        self.lmax = 2500
        self.lens_potential_accuracy = 0

        # Internal grid params
        self.N_k_ode = 200
        self.N_k_fine = 4000
        self.N_tau = 2000

        # ODE solver tolerances
        self.rtol = 1e-6
        self.atol = 1e-10

        # Parallelism
        self.n_devices = None  # None = auto-detect
        self.chunk_size = 64   # k-modes per chunk for 'chunked' parallel_mode


    def set_cosmology(self, H0=None, ombh2=None, omch2=None, omk=0,
                      tau=None, zrei=None, mnu=None, nnu=None,
                      YHe=None, TCMB=None,
                      neutrino_hierarchy=None, num_massive_neutrinos=None,
                      w=None, wa=None, cs2_fld=None, dark_energy_model=None,
                      deltazrei=None, helium_redshift=None,
                      helium_delta_redshift=None, reion_exponent=None,
                      nonlinear=None, cosmomc_theta=None):
        """Set cosmological parameters.

        The expansion rate is given either by ``H0`` or by the acoustic-scale keyword ``cosmomc_theta`` (the bare theta_s, about 0.0104; the attribute then holds 100*theta_s), never both. With the acoustic scale, ``get_results``
        solves for ``H0`` using the differentiable background-only shoot; giving H0 directly is the
        default path.

        Reionization is set either by the optical depth ``tau`` (default,
        ``input_tau_reion=True``) or by the midpoint redshift ``zrei``. Giving ``zrei`` selects the
        redshift input (``input_tau_reion=False``), which needs no root find.

        The dark-energy arguments (w, wa, cs2_fld), the reionization knobs (deltazrei, helium_*,
        reion_exponent) and nonlinear are opt-in extensions with neutral defaults.
        """
        if H0 is not None and cosmomc_theta is not None:
            raise ValueError(
                "set_params: pass either H0 or cosmomc_theta, not both "
                "(H0 is derived from cosmomc_theta when the latter is set)."
            )
        if cosmomc_theta is not None:
            # The argument is the bare theta (about 0.0104); keep it times 100, the scale the shoot uses.
            self.cosmomc_theta = 100.0 * cosmomc_theta
        if H0 is not None:
            self.H0 = H0
        if ombh2 is not None:
            self.ombh2 = ombh2
        if omch2 is not None:
            self.omch2 = omch2
        self.omk = omk
        if tau is not None:
            self.tau = tau
        # Reionization input switch: zrei selects the redshift input.
        if zrei is not None:
            self.z_reion = zrei
            self.input_tau_reion = False
        if mnu is not None:
            self.mnu = mnu
        if nnu is not None:
            self.nnu = nnu
        if YHe is not None:
            self.YHe = YHe
        if TCMB is not None:
            self.TCMB = TCMB
        if neutrino_hierarchy is not None:
            self.neutrino_hierarchy = neutrino_hierarchy
        if num_massive_neutrinos is not None:
            self.num_massive_neutrinos = num_massive_neutrinos
        if w is not None:
            self.w0 = w
        if wa is not None:
            self.wa = wa
        if cs2_fld is not None:
            self.cs2_fld = cs2_fld
        if dark_energy_model is not None:
            self.dark_energy_model = dark_energy_model
        if deltazrei is not None:
            self.delta_zrei = deltazrei
        if helium_redshift is not None:
            self.helium_redshift = helium_redshift
        if helium_delta_redshift is not None:
            self.helium_delta_redshift = helium_delta_redshift
        if reion_exponent is not None:
            self.reion_exponent = reion_exponent
        if nonlinear is not None:
            self.nonlinear = nonlinear

    def set_for_lmax(self, lmax, lens_potential_accuracy=0):
        """Set maximum multipole and lensing accuracy."""
        self.lmax = lmax
        self.lens_potential_accuracy = lens_potential_accuracy

    def to_cosmo_params(self):
        """Convert to the internal dict format used by compute_cls etc."""
        return {
            'omega_b_h2': self.ombh2,
            'omega_c_h2': self.omch2,
            'h': self.H0 / 100,
            'n_s': self.InitPower.ns,
            'A_s': self.InitPower.As,
            'tau_reion': self.tau,
            'N_eff': self.nnu,
            'T_cmb': self.TCMB,
            'Y_He': self.YHe,
            'k_pivot': self.InitPower.pivot_scalar,
            'ell_max': self.lmax,
            'mnu': self.mnu,
            'n_run': self.InitPower.nrun,
            # Opt-in extension params (neutral by default).
            'w0': self.w0,
            'wa': self.wa,
            'cs2_fld': self.cs2_fld,
            'dark_energy_model': self.dark_energy_model,
            'omk': self.omk,
            'r': self.InitPower.r,
            'n_t': self.InitPower.nt,
            'pivot_tensor': self.InitPower.pivot_tensor,
            'delta_zrei': self.delta_zrei,
            'helium_redshift': self.helium_redshift,
            'helium_delta_redshift': self.helium_delta_redshift,
            'reion_exponent': self.reion_exponent,
            'z_reion': self.z_reion,
            'input_tau_reion': self.input_tau_reion,
            'nonlinear': self.nonlinear,
            'neutrino_hierarchy': self.neutrino_hierarchy,
        }


class BoltzmannResults:
    """Results container."""

    def __init__(self, bg, thermo, cls_result, params_dict, pars):
        self._bg = bg
        self._thermo = thermo
        self._cls = cls_result
        self._params = params_dict
        self._pars = pars

    def get_cmb_power_spectra(self, CMB_unit='muK', spectra=None):
        """Get CMB power spectra in D_ell format.

        Returns dict with keys: 'unlensed_scalar', 'total', 'lensed_scalar',
        'lens_potential'.
        Each value is (lmax+1, 4) array with columns [TT, EE, BB, TE].
        """
        lmax = self._pars.lmax
        result_unlensed = np.zeros((lmax + 1, 4))
        ells = self._cls['ells']  # starts at 2

        # Scale factor for units
        if CMB_unit == 'muK':
            scale = 1.0  # already in muK^2
        elif CMB_unit == '1':
            scale = 1.0 / (self._params['T_cmb'] * 1e6) ** 2
        else:
            scale = 1.0

        result_unlensed[ells, 0] = np.asarray(self._cls['Dl_TT']) * scale  # TT
        result_unlensed[ells, 1] = np.asarray(self._cls['Dl_EE']) * scale  # EE
        # BB = 0 for unlensed scalar
        result_unlensed[ells, 3] = np.asarray(self._cls['Dl_TE']) * scale  # TE

        # Lensing potential: [L(L+1)]^2 C_L^{pp}/(2pi)
        result_lens = np.zeros((lmax + 1, 4))
        if 'Dl_pp' in self._cls:
            result_lens[ells, 0] = np.asarray(self._cls['Dl_pp'])

        # Lensed spectra
        result_lensed = result_unlensed.copy()
        if 'lensed' in self._cls:
            lensed = self._cls['lensed']
            result_lensed[ells, 0] = np.asarray(lensed['Dl_TT_lensed']) * scale
            result_lensed[ells, 1] = np.asarray(lensed['Dl_EE_lensed']) * scale
            result_lensed[ells, 2] = np.asarray(lensed['Dl_BB_lensed']) * scale
            result_lensed[ells, 3] = np.asarray(lensed['Dl_TE_lensed']) * scale

        spectra_dict = {
            'unlensed_scalar': result_unlensed,
            'total': result_lensed,
            'lensed_scalar': result_lensed,
            'lens_potential': result_lens,
        }

        if spectra is not None:
            return {k: spectra_dict[k] for k in spectra if k in spectra_dict}
        return spectra_dict

    def hubble_parameter(self, z):
        """H(z) in km/s/Mpc."""
        return _map_over_scale_factors(
            z, lambda a_i: float(hubble(jnp.float64(a_i), self._bg)) * c_km_s)

    def angular_diameter_distance(self, z):
        """Angular diameter distance d_A(z) in Mpc."""
        tau0 = float(self._bg['tau0'])
        return _map_over_scale_factors(
            z, lambda a_i: (tau0 - float(conformal_time(jnp.float64(a_i), self._bg))) * a_i)

    def comoving_radial_distance(self, z):
        """Comoving radial distance chi(z) in Mpc."""
        tau0 = float(self._bg['tau0'])
        return _map_over_scale_factors(
            z, lambda a_i: tau0 - float(conformal_time(jnp.float64(a_i), self._bg)))

    def conformal_time(self, z):
        """Conformal time eta(z) in Mpc."""
        return _map_over_scale_factors(
            z, lambda a_i: float(conformal_time(jnp.float64(a_i), self._bg)))

    def sound_horizon(self, z):
        """Sound horizon r_s(z) in Mpc."""
        return _map_over_scale_factors(
            z, lambda a_i: float(sound_horizon(jnp.float64(a_i), self._bg)))

    def get_derived_params(self):
        """Get derived cosmological parameters."""
        z_star = float(self._thermo.get('z_star', 1090))
        a_star = _scale_factor(z_star)
        r_s = float(sound_horizon(jnp.float64(a_star), self._bg))
        tau0 = float(self._bg['tau0'])
        # theta_* = r_s(z_*) / D_M(z_*) in radians: the comoving sound horizon over the transverse comoving
        # distance.
        chi_star = tau0 - float(conformal_time(jnp.float64(a_star), self._bg))
        K = float(self._bg.get('K', 0.0))          # curvature (Mpc^-2, K = -omk H0^2)
        if K > 0:
            d_M_star = np.sin(np.sqrt(K) * chi_star) / np.sqrt(K)       # transverse comoving distance
        elif K < 0:
            d_M_star = np.sinh(np.sqrt(-K) * chi_star) / np.sqrt(-K)
        else:
            d_M_star = chi_star
        theta_star = r_s / d_M_star

        # Sound horizon at the drag epoch (the BAO standard ruler). The drag-epoch sound horizon is returned when z_drag is present in the
        # thermodynamics dictionary.
        if 'z_drag' in self._thermo:
            z_drag = float(self._thermo['z_drag'])
            a_drag = _scale_factor(z_drag)
            rdrag = float(sound_horizon(jnp.float64(a_drag), self._bg))
        else:
            z_drag = z_star
            rdrag = r_s

        # Matter-radiation equality from the density coefficients (massless species).
        radiation = self._bg['grhog'] + self._bg['grhornomass']
        matter = self._bg['grhoc'] + self._bg['grhob']
        a_equality = float(radiation / matter)
        z_equality = 1.0 / a_equality - 1.0

        k_D = float(self._thermo.get('k_D', 0.14))

        # Two background-only derived scalars: the acoustic scale 100*theta_s with the Hu & Sugiyama z*
        # (the value usually sampled in parameter inference), and the cosmic age in Gyr.
        theta_acoustic_100 = float(_acoustic_theta(self._params))
        age = float(self._bg.get('age_Gyr', age_Gyr(self._bg)))

        return {
            'zstar': z_star,
            'rstar': r_s,
            'thetastar': 100 * theta_star,  # 100 theta_*
            'cosmomc_theta': theta_acoustic_100,
            'age': age,
            'zdrag': z_drag,
            'rdrag': rdrag,
            'kd': k_D,
            'zeq': z_equality,
        }


def get_results(pars):
    """Compute cosmological results from parameters.

    This is the main entry point.
    """
    params_dict = pars.to_cosmo_params()

    # When an acoustic scale was given, solve for H0 from it before the background and the cache key
    # are built, so that everything downstream sees a concrete h. If H0 was given directly this
    # block is skipped and the results are unchanged.
    if getattr(pars, 'cosmomc_theta', None) is not None:
        h_solved = float(_shoot_H0_from_theta_s(pars.cosmomc_theta, params_dict)) / 100.0
        params_dict = {**params_dict, 'h': h_solved}
        pars.H0 = 100.0 * h_solved

    # Check that neutrino_hierarchy takes its supported value (a non-zero omk is rejected
    # later, by compute_cls).
    from gravitax.params import _check_supported_params
    _check_supported_params(params_dict, pars=pars)

    bg = compute_background(params_dict)
    input_tau_reion = getattr(pars, 'input_tau_reion', True)
    thermo = compute_thermodynamics(bg, params_dict,
                                    input_tau_reion=input_tau_reion)
    # Lensing moves power between multipoles, so the lensed spectra up to lmax need the unlensed spectra above lmax:
    # with lensing on, the unlensed spectra are computed to lmax + LENS_MARGIN and every returned spectrum is cut at lmax.
    lensing = pars.lens_potential_accuracy > 0
    lmax = int(params_dict['ell_max'])
    params_cls = {**params_dict, 'ell_max': lmax + LENS_MARGIN} if lensing else params_dict
    cls_result = compute_cls(bg, thermo, params_cls,
                             N_k_ode=pars.N_k_ode,
                             N_k_fine=pars.N_k_fine,
                             N_tau=pars.N_tau,
                             rtol=pars.rtol, atol=pars.atol,
                             n_devices=pars.n_devices,
                             chunk_size=pars.chunk_size,
                             bessel_dx=0.1)   # spacing in x of the tabulated spherical Bessel functions

    # Compute lensed spectra if requested. Thread the unlensed BB (tensor BB;
    # zero for scalars) into the spin-2 <EE+-BB> lensing so the lensed total BB =
    # lensed(scalar EE + tensor EE/BB).
    if pars.lens_potential_accuracy > 0 and 'Dl_pp' in cls_result:
        lensed = compute_lensed_cls(
            cls_result['ells'],
            cls_result['Dl_TT'],
            cls_result['Dl_EE'],
            cls_result['Dl_TE'],
            cls_result['Dl_pp'],
            dl_bb=cls_result.get('Dl_BB', 0.0),
        )
        cls_result['lensed'] = lensed
    if lensing:
        cls_result = _cut_at_lmax(cls_result, lmax)

    return BoltzmannResults(bg, thermo, cls_result, params_dict, pars)


def _cut_at_lmax(cls_result, lmax):
    """The spectra of cls_result (and of its 'lensed' dict) on the multipoles ells <= lmax."""
    ells = np.asarray(cls_result['ells'])
    n, keep = ells.size, int(np.sum(ells <= lmax))

    def cut(v):
        return v[:keep] if (np.ndim(v) >= 1 and np.shape(v)[0] == n) else v
    out = {k: cut(v) for k, v in cls_result.items() if k != 'lensed'}
    if 'lensed' in cls_result:
        out['lensed'] = {k: cut(v) for k, v in cls_result['lensed'].items()}
    return out


def set_params(H0=67.36, ombh2=0.02237, omch2=0.1200,
               tau=0.0544, ns=0.9649, As=2.1e-9,
               mnu=0.0, nnu=3.044, YHe=0.245, TCMB=2.7255,
               lmax=2500, pivot_scalar=0.05, nrun=0.0,
               omk=0.0, neutrino_hierarchy='degenerate',
               num_massive_neutrinos=1,
               lens_potential_accuracy=0,
               rtol=1e-6, atol=1e-10, n_devices=None, chunk_size=64,
               r=0.0, nt=None, pivot_tensor=0.05,
               w=-1.0, wa=0.0, cs2_fld=1.0, dark_energy_model='fluid',
               deltazrei=0.5, helium_redshift=3.5, helium_delta_redshift=0.4,
               reion_exponent=1.5, nonlinear=False,
               cosmomc_theta=None, zrei=None):
    """Build a parameter object from keyword arguments.

    The expansion rate is given either by ``H0`` or by the acoustic-scale keyword (the bare theta_s,
    about 0.0104). With the acoustic scale, ``get_results`` solves for
    H0 through the differentiable background-only shoot, and ``H0`` is ignored, so it can stay at its
    default.

    Only spatially flat cosmologies are supported: a non-zero ``omk`` is accepted here, but
    ``get_results`` (through ``compute_cls``) raises NotImplementedError for it.

    The opt-in extensions (dark energy w/wa/cs2_fld, the reionization knobs
    deltazrei, helium_* and reion_exponent, and nonlinear) have neutral defaults.
    """
    pars = BoltzmannParams()
    # With an acoustic scale given, the default H0 is not forwarded (the two exclude each other);
    # get_results derives H0 from theta.
    H0_arg = None if cosmomc_theta is not None else H0
    pars.set_cosmology(H0=H0_arg, ombh2=ombh2, omch2=omch2, omk=omk,
                       tau=tau, zrei=zrei, mnu=mnu, nnu=nnu, YHe=YHe, TCMB=TCMB,
                       neutrino_hierarchy=neutrino_hierarchy,
                       num_massive_neutrinos=num_massive_neutrinos,
                       w=w, wa=wa, cs2_fld=cs2_fld, dark_energy_model=dark_energy_model,
                       deltazrei=deltazrei, helium_redshift=helium_redshift,
                       helium_delta_redshift=helium_delta_redshift,
                       reion_exponent=reion_exponent, nonlinear=nonlinear,
                       cosmomc_theta=cosmomc_theta)
    pars.InitPower.set_params(As=As, ns=ns, nrun=nrun, pivot_scalar=pivot_scalar,
                              r=r, nt=nt, pivot_tensor=pivot_tensor)
    pars.set_for_lmax(lmax, lens_potential_accuracy=lens_potential_accuracy)
    pars.rtol = rtol
    pars.atol = atol
    pars.n_devices = n_devices
    pars.chunk_size = chunk_size
    return pars
