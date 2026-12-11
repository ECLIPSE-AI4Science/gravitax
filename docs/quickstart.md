# Quickstart

Three short examples. The first runs on a CPU. The other two need the GPU route
(see [Installation](installation.md)).

## 1. JAX route: lensed spectra and the linear matter power spectrum

`set_params` and `get_results` solve one cosmology. The first call compiles the
solver.

```python
from gravitax import set_params, get_results, compute_pk
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.power_spectrum import PK_PERFORMANCE_RECOMB_SPLIT

pars = set_params(H0=67.36, ombh2=0.02237, omch2=0.1200,
                  As=2.1e-9, ns=0.9649, tau=0.0544,
                  lmax=2500, lens_potential_accuracy=1)   # lens_potential_accuracy > 0 turns on lensing
results = get_results(pars)

# CMB power spectra: (lmax+1, 4) arrays, columns [TT, EE, BB, TE], D_l in muK^2.
spectra = results.get_cmb_power_spectra()
lensed = spectra["lensed_scalar"]
print(lensed[220, 0])        # lensed D_l^TT at l = 220

# Linear matter power spectrum and sigma_8 (a separate perturbation solve).
p = pars.to_cosmo_params()
bg = compute_background(p)
thermo_pk = compute_thermodynamics(bg, p, recomb_split=PK_PERFORMANCE_RECOMB_SPLIT)
pk = compute_pk(bg, thermo_pk, p, precision="performance")
print(pk["sigma_8"][0])      # sigma_8 at z = 0
```

`compute_pk` runs here with `precision="performance"`, a faster configuration of its solve, which takes the
thermodynamics built with `recomb_split=PK_PERFORMANCE_RECOMB_SPLIT`.

`compute_pk` and `compute_cls_and_pk` can be differentiated directly with JAX: for example, the
derivative of σ₈ with respect to ω_c h², continuing from the example above:

```python
import jax

def sigma8_of(omch2):
    q = {**p, "omega_c_h2": omch2}
    bg = compute_background(q)
    thermo_pk = compute_thermodynamics(bg, q, recomb_split=PK_PERFORMANCE_RECOMB_SPLIT)
    return compute_pk(bg, thermo_pk, q, precision="performance")["sigma_8"][0]

dsigma8_domch2 = jax.jacfwd(sigma8_of)(0.1200)
```

`compute_cls` is differentiated with its default options on grids fixed at a reference cosmology, passed as the keywords
`tau_out`,
`k_fine` and `bessel_xmax` (see the [API reference](api.md));
`examples/03_differentiable_gradient.py` in the repository shows the steps.

## 2. GPU route: spectra for a batch of cosmologies

`gpu_spectra` computes the lensed TT, EE, TE spectra and the lensing potential
spectrum for a whole batch in one call, at a named setting (see
[Settings](settings.md)).

```python
from gravitax import gpu_spectra

params = {"omega_b_h2": [0.02237, 0.02240], "omega_c_h2": [0.1200, 0.1195],
          "h": [0.6736, 0.6740], "n_s": [0.9649, 0.9650],
          "A_s": [2.10e-9, 2.11e-9], "tau_reion": [0.0544, 0.0550]}

out = gpu_spectra(params)        # setting="default"; a batch of B = 2 cosmologies
out["ell"]                       # 2 ... 2500
out["tt"], out["ee"], out["te"]  # lensed D_l = l(l+1) C_l / 2pi [muK^2], shape (B, n_ell)
out["pp"]                        # [L(L+1)]^2 C_L^phiphi / 2pi, shape (B, n_ell)
```

## 3. GPU route: spectra with their exact derivatives

`gpu_derivatives` returns the same spectra together with their exact
derivatives. It runs at its own setting, so call it in a Python process of its own.
```python
from gravitax import gpu_derivatives

out = gpu_derivatives(params)    # setting="default_derivatives"; the same params as above
out["tt"], out["ee"], out["te"], out["pp"]   # the spectra, as from gpu_spectra
out["d_tt"]                      # shape (B, 5, n_ell)
out["directions"]                # ("omega_b_h2", "omega_c_h2", "h", "logA", "n_s")
```

`gpu_pk_derivatives` returns the linear matter power spectrum at z = 0 with its derivatives along the same
directions. It runs at its own setting, so call it in a Python process of its own.

```python
from gravitax import gpu_pk_derivatives

pk = gpu_pk_derivatives(params)  # setting="default_pk_derivatives"
pk["k"], pk["pk"]                # k [1/Mpc] (400 values, 1e-4 to 1) and P(k) [Mpc^3], shape (B, 400)
pk["d_pk"]                       # shape (B, 5, 400)
```

`out["d_tt"][b, i]` is the derivative of D_l^TT of cosmology `b` with respect to
`out["directions"][i]`, where `logA = ln(1e10 A_s)`. The keys `d_ee`, `d_te`,
`d_pp` and `d_bb` hold the other spectra.
## More

[`examples/`](https://github.com/ECLIPSE-AI4Science/gravitax/tree/main/examples)
in the repository has runnable scripts for the CMB spectra, P(k) with σ₈, and
exact gradients compared with finite differences.
