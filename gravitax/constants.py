"""Physical constants and atomic data used by the Boltzmann solver.

The raw values are in SI units; the speed of light is given both in km/s and in m/s. The solver itself
works with c = 1 and distances in Mpc. The coefficients at the end of the file combine the raw values
into the factors that the recombination and thermal-history equations use.
"""

import jax.numpy as jnp

# ---- Speed of light ----
c_km_s = 2.99792458e5               # in km/s
c_SI = c_km_s * 1e3                 # in m/s

# ---- Masses, couplings and radiation constants (SI) ----
G = 6.67430e-11                      # Newton's constant (m^3 kg^-1 s^-2)
h_P = 6.62607015e-34                 # Planck's constant (J s)
k_B = 1.380649e-23                   # Boltzmann's constant (J K^-1)
sigma_SB = 5.670374419e-8            # Stefan-Boltzmann constant (W m^-2 K^-4)
m_e = 9.1093837015e-31               # mass of the electron (kg)
sigma_T = 6.6524587321e-29           # Thomson scattering cross section (m^2)
m_H = 1.673575e-27                   # mass of a hydrogen atom (kg)
m_He4 = 6.646479073e-27              # mass of a helium-4 atom (kg)
not4 = m_He4 / m_H                   # helium-to-hydrogen atomic mass ratio, about 3.97

# ---- Length and time units ----
Mpc_in_m = 30.856775814913673e21     # metres per megaparsec
# Seconds per gigayear, using the Julian year of 365.25 days.
SECONDS_PER_GYR = 365.25 * 24.0 * 3600.0 * 1e9

# ---- Atomic energy levels, as wavenumbers (m^-1) ----
L_H_ion = 1.096787737e7              # hydrogen ground state to the continuum
L_H_alpha = 8.225916453e6            # hydrogen n=2 level above the ground state (Lyman-alpha line)
L_He_2s = 1.66277434e7               # neutral helium 2^1S_0 level
L_He_2p = 1.71134891e7               # neutral helium 2^1P_1 level
L_He1_ion = 1.98310772e7             # neutral helium ground state to the continuum
L_He2_ion = 4.389088863e7            # singly ionised helium ground state to the continuum

# ---- Two-photon decay and Einstein rates (s^-1) ----
Lambda_2s1s = 8.2245809               # hydrogen 2s to 1s, two photons
Lambda_He = 51.3                      # neutral helium 2s to 1s, two photons
A2P_s = 1.798287e9                    # neutral helium 2^1P_1 to 1^1S_0, Einstein A
A2P_t = 177.58                        # neutral helium 2^3P_1 to 1^1S_0, Einstein A

# ---- Helium triplet levels (m^-1) and photoionisation cross sections (m^2) ----
L_He2St_ion = 3.8454693845e6          # 2^3S_1 level to the continuum
L_He_2St = 1.5985597526e7             # neutral helium 2^3S_1 level
L_He_2Pt = 1.690871466e7              # neutral helium 2^3P_1 level
sigma_He_2Pt = 1.484872e-22           # triplet photoionisation cross section
sigma_He_2Ps = 1.436289e-22           # singlet photoionisation cross section

# ---- RECFAST hydrogen fudge factor (the value that goes with the K-correction Gaussians below) ----
RECFAST_fudge = 1.125

# ---- RECFAST K-correction: two Gaussians in ln(1+z) ----
AGauss1 = -0.14
AGauss2 = 0.079
zGauss1 = 7.28
zGauss2 = 6.73
wGauss1 = 0.18
wGauss2 = 0.33

# =====================================================================================================
# Helium-refit variant of RECFAST (selected with recombination='recfast_he_fit').
#
# The refit follows Lewis et al. (2026), JCAP 10, 013, Sec. 5. The values below carry full precision. Two of
# the quantities of the standard model are refitted to a detailed multi-level recombination calculation:
# the K-correction Gaussians and the exponent of the helium singlet continuum opacity. A third, new
# ingredient is a multiplicative correction applied to the summed (singlet plus triplet) helium
# ionisation derivative.
#
# These are used by recombination='recfast_he_fit'; the standard constants above are used by
# recombination='recfast' (the default). The hydrogen fudge factor is not refitted:
# the helium-refit variant reuses RECFAST_fudge.
# =====================================================================================================

# K-correction Gaussians, refitted.
AGAUSS1_HEFIT = -0.1395272483
AGAUSS2_HEFIT = 0.0729891952
ZGAUSS1_HEFIT = 7.2813061282
ZGAUSS2_HEFIT = 6.7667038679
WGAUSS1_HEFIT = 0.1638966410
WGAUSS2_HEFIT = 0.2785834127

# Exponent b of the singlet continuum-opacity fit A / (1 + a gamma^b) (a = 0.36), which sets the escape of
# the 2^1P line through absorption by neutral hydrogen. The standard path uses b = 0.86
# (see thermodynamics._HCONT_SINGLET_EXP).
RECFAST_FUDGE_HE_HEFIT = 0.8472367977

# Multiplicative correction to the summed helium derivative:
#     u = (z_scale - HE_RATE_Z0) / HE_RATE_WIDTH
#     factor = 1 + (a0 + a1*u + a2*u^2) / (1 + d2*u^2 + d4*u^4)
# It acts only for HE_RATE_ZMIN < z_scale < HE_RATE_ZMAX and equals 1 outside that open interval.
HE_RATE_A0_HEFIT = 0.07805480599148856
HE_RATE_A1_HEFIT = 0.899368710079757
HE_RATE_A2_HEFIT = -3.063896868095767
HE_RATE_D2_HEFIT = 3.752520187028219
HE_RATE_D4_HEFIT = 18.126758791787946
HE_RATE_Z0_HEFIT = 1968.1134791219417
HE_RATE_WIDTH_HEFIT = 774.0312440582285
HE_RATE_ZMIN_HEFIT = 1500.0
HE_RATE_ZMAX_HEFIT = 3000.0

# ---- Coefficients combined from the constants above ----
# A photon wavenumber L (m^-1) corresponds to a temperature h c L / k_B.
_HC = h_P * c_SI


def _wavenumber_to_kelvin(wavenumber):
    """Photon energy for a wavenumber in m^-1, as a temperature E / k_B in K."""
    return _HC * wavenumber / k_B


def _line_volume(wavenumber):
    """lambda^3 / (8 pi) for a line of the given wavenumber, in m^3 (Sobolev escape factor)."""
    return (1.0 / wavenumber)**3 / (8 * jnp.pi)


_two_pi_me = 2 * jnp.pi * m_e
CR = _two_pi_me * k_B / h_P**2                     # Saha prefactor (m^-2 K^-1)

# Hydrogen
CB1 = _wavenumber_to_kelvin(L_H_ion)               # ionisation temperature
CDB = _wavenumber_to_kelvin(L_H_ion - L_H_alpha)   # binding temperature of the n=2 shell
CL = _wavenumber_to_kelvin(L_H_alpha)              # Lyman-alpha temperature
CK = _line_volume(L_H_alpha)                       # Lyman-alpha line volume

# Neutral and singly ionised helium
CB1_He1 = _wavenumber_to_kelvin(L_He1_ion)
CB1_He2 = _wavenumber_to_kelvin(L_He2_ion)
CDB_He = _wavenumber_to_kelvin(L_He1_ion - L_He_2s)    # binding temperature of the 2s level
CL_He = _wavenumber_to_kelvin(L_He_2s)                 # temperature of the 2s level
Bfact = _wavenumber_to_kelvin(L_He_2p - L_He_2s)       # 2p-2s splitting
CK_He = _line_volume(L_He_2p)                          # singlet 2p line volume

# Helium triplet
CL_PSt = _wavenumber_to_kelvin(L_He_2Pt - L_He_2St)    # 2^3P-2^3S splitting
CB1_He2St = _wavenumber_to_kelvin(L_He2St_ion)         # ionisation temperature of 2^3S
CL_He_2St = _wavenumber_to_kelvin(L_He_2St)            # temperature of the 2^3S level

# Radiation constant and Compton cooling
a_rad = 4 * sigma_SB / c_SI                            # J m^-3 K^-4
_thomson_per_momentum = sigma_T / (m_e * c_SI)
CT = (8.0 / 3.0) * _thomson_per_momentum * a_rad       # Compton cooling coefficient (s^-1 K^-4)

# Baryon sound-speed prefactor (K^-1)
_mH_c2 = m_H * c_SI**2
barssc0 = k_B / _mH_c2
