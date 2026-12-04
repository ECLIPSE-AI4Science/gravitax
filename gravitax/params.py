"""Cosmological parameters for the Boltzmann solver.

Default: Planck 2018 best-fit flat LCDM.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict
import jax.numpy as jnp


@dataclass
class CosmologicalParams:
    """Cosmological parameters for flat LCDM.

    All six LCDM parameters plus derived/fixed quantities.
    Can be converted to a dict.
    """
    omega_b_h2: float = 0.02237      # Omega_b h^2 -- baryon density
    omega_c_h2: float = 0.1200       # Omega_c h^2 -- CDM density
    h: float = 0.6736                # H0 / (100 km/s/Mpc)
    n_s: float = 0.9649              # tilt of the primordial scalar spectrum
    A_s: float = 2.1e-9              # scalar amplitude at k_pivot
    tau_reion: float = 0.0544        # optical depth to reionisation

    # Parameters normally held fixed in standard LCDM fits
    N_eff: float = 3.044             # effective number of neutrino species
    T_cmb: float = 2.7255            # present-day CMB temperature in K
    Y_He: float = 0.245              # primordial helium mass fraction
    k_pivot: float = 0.05            # pivot scale (Mpc^-1)
    ell_max: int = 2500              # highest multipole computed

    # Extension fields
    mnu: float = 0.0                  # sum of neutrino masses (eV)
    num_massive_nu: int = 1           # number of massive species
    neutrino_hierarchy: str = 'degenerate'  # 'degenerate', 'normal', 'inverted'
    n_run: float = 0.0                # running of spectral index dns/dlnk

    # Opt-in extension fields with neutral defaults. Fields outside this release keep their neutral default.
    w0: float = -1.0                  # CPL dark energy w(a)=w0+wa(1-a)
    wa: float = 0.0                   # CPL wa
    cs2_fld: float = 1.0              # DE rest-frame sound speed^2
    dark_energy_model: str = 'fluid'  # 'fluid' (CPL, non-crossing)
    omk: float = 0.0                  # curvature density Omega_k
    r: float = 0.0                    # tensor-to-scalar ratio
    n_t: float = None                 # tensor tilt (None -> -r/8 consistency)
    pivot_tensor: float = 0.05        # tensor pivot scale (Mpc^-1)
    delta_zrei: float = 0.5           # reionization width Delta z
    helium_redshift: float = 3.5      # HeII reionization redshift
    helium_delta_redshift: float = 0.4  # HeII reionization width
    reion_exponent: float = 1.5       # reionization x_e(z) exponent
    # z-input reionization. Default None = derive from tau_reion when
    # the z-input mode is selected (input_tau_reion=False), so the z-input mode at the
    # default reproduces the tau-input mode at the default. The
    # tau-input mode (default) ignores z_reion entirely.
    z_reion: float = None             # reionization midpoint z (input switch mode)
    nonlinear: bool = False           # HALOFIT nonlinear matter power
    recombination: str = 'recfast'    # recombination model: 'recfast' (default) or 'recfast_he_fit' (RECFAST
                                       # with the helium refit); other values are validated by compute_thermodynamics
    recombination_fudge: float = 1.0  # mod_recomb recombination-efficiency knob

    def to_dict(self) -> Dict:
        """Convert to dict."""
        return asdict(self)

    def validate_de(self):
        """Validate the dark-energy model selection. Returns self.

        The dark-energy model is 'fluid'.
        """
        _validate_de(self.dark_energy_model, self.cs2_fld)
        return self

    @classmethod
    def from_short_names(cls, H0=67.36, ombh2=0.02237, omch2=0.1200,
                         tau=0.0544, mnu=0.0, nnu=3.044,
                         YHe=0.245, TCMB=2.7255,
                         ns=0.9649, As=2.1e-9, pivot_scalar=0.05,
                         lmax=2500, nrun=0.0,
                         neutrino_hierarchy='degenerate',
                         num_massive_neutrinos=1):
        """Build the parameter set from the short names (H0, ombh2, omch2, tau, ns, As, ...)."""
        return cls(
            omega_b_h2=ombh2, omega_c_h2=omch2, h=H0 / 100,
            n_s=ns, A_s=As, tau_reion=tau,
            N_eff=nnu, T_cmb=TCMB, Y_He=YHe,
            k_pivot=pivot_scalar, ell_max=lmax,
            mnu=mnu, num_massive_nu=num_massive_neutrinos,
            neutrino_hierarchy=neutrino_hierarchy, n_run=nrun,
        )


@dataclass(frozen=True)
class PrecisionPreset:
    """Numerical precision settings (not traced by JAX).

    Controls grid sizes, tolerances, and solver settings.
    Use classmethods for standard presets.
    """
    N_k_ode: int = 400
    N_k_fine: int = 6000
    N_tau: int = 2000
    lmax: int = 25
    solver: str = 'rodas5p'
    rtol: float = 1e-6
    atol: float = 1e-10
    max_steps: int = 32768
    chunk_size: int = 64
    ode_on_fine_grid: bool = True
    lens_method: str = 'limber_hybrid'
    rsa_threshold: float = 160.0
    ufa_threshold: float = 240.0

    @classmethod
    def fast(cls):
        """Fast preset for fitting / HMC."""
        return cls(N_k_ode=200, N_k_fine=4000, N_tau=1000, lmax=15,
                   rtol=1e-3, atol=1e-7, max_steps=4096, chunk_size=64)

    @classmethod
    def default(cls):
        """Default preset."""
        return cls(N_k_ode=400, N_k_fine=6000, N_tau=2000, lmax=25,
                   rtol=1e-6, atol=1e-10, max_steps=32768, chunk_size=64)

    @classmethod
    def accurate(cls):
        """Science-grade preset."""
        return cls(N_k_ode=400, N_k_fine=10000, N_tau=2000, lmax=25,
                   rtol=1e-6, atol=1e-11, max_steps=32768, chunk_size=64)

    def to_kwargs(self):
        """Convert to keyword arguments for compute_cls."""
        return {
            'N_k_ode': self.N_k_ode, 'N_k_fine': self.N_k_fine,
            'N_tau': self.N_tau, 'solver': self.solver,
            'rtol': self.rtol, 'atol': self.atol,
            'max_steps': self.max_steps, 'lmax': self.lmax,
            'chunk_size': self.chunk_size,
            'ode_on_fine_grid': self.ode_on_fine_grid,
            'lens_method': self.lens_method,
            'rsa_threshold': self.rsa_threshold,
            'ufa_threshold': self.ufa_threshold,
        }


# Default Planck 2018 parameters as a dict
default_params = CosmologicalParams().to_dict()


# Parameters outside this release: (dict_key, pars_attr_or_None, neutral_value, message).
_RESERVED_PARAMS = (
    ('neutrino_hierarchy', 'neutrino_hierarchy', 'degenerate',
     "This configuration is not available in this release."),
)


def _is_neutral(val, neutral):
    """True iff ``val`` equals the neutral default (None / bool / str / numeric aware)."""
    if neutral is None:
        return val is None
    if isinstance(neutral, bool):
        return bool(val) == neutral
    if isinstance(neutral, str):
        return val == neutral
    return float(val) == float(neutral)


def _validate_de(dark_energy_model, cs2_fld):
    """Shared DE-model validation. Raises; no return.

    The dark-energy backend is 'fluid' (CPL).
    """
    if dark_energy_model == 'ppf':
        raise NotImplementedError("This configuration is not available in this release.")
    if dark_energy_model != 'fluid':
        raise ValueError(f"dark_energy_model={dark_energy_model!r}; expected 'fluid'.")


def _check_supported_params(params, pars=None):
    """Validate parameters outside this release (NotImplementedError).

    ``params`` is the cosmology dict; ``pars`` (optional) is the BoltzmannParams object,
    also checked, for any parameter its ``to_cosmo_params()`` does not carry.
    """
    for key, attr, neutral, msg in _RESERVED_PARAMS:
        val = params.get(key, neutral)
        if pars is not None and _is_neutral(val, neutral) and attr is not None:
            val = getattr(pars, attr, neutral)
        if not _is_neutral(val, neutral):
            raise NotImplementedError(msg)
    # Validate the DE-model selection (dict callers).
    _validate_de(params.get('dark_energy_model', 'fluid'),
                 params.get('cs2_fld', 1.0))
