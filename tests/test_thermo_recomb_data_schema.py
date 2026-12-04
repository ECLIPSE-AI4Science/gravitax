"""The thermo dict has ONE schema, with and without recomb_data.

compute_thermodynamics(recomb_data=recomb) -- precomputed recombination data --
returns the same keys (r_s, k_D, delta_tau_rec, ...) as the default path; the acoustic node placement reads r_s.
This test pins that contract.
"""
import numpy as np

from gravitax.background import compute_background
from gravitax.thermodynamics import (
    solve_recombination_history, compute_thermodynamics, CL_SAFE_RECOMB_SEGSCAN_FULL)
from tests._fiducial import FIDUCIAL_THETA, _theta_to_params

DERIVED_KEYS = ('r_s', 'k_D', 'delta_tau_rec', 'tau_star', 'z_star',
                'tau_reion', 'delta_tau_reion')


def test_recomb_data_path_has_same_schema_and_values():
    p = _theta_to_params(FIDUCIAL_THETA)
    bg = compute_background(p)
    th_plain = compute_thermodynamics(bg, p)
    # The default recombination is the segscan solve. The recomb_data path equals the inline path
    # (bit-identical) when the precomputed recomb uses the same method, so compute it with the segscan config.
    recomb = solve_recombination_history(bg, p, recomb_segscan=dict(CL_SAFE_RECOMB_SEGSCAN_FULL))
    th_hoist = compute_thermodynamics(bg, p, recomb_data=recomb)

    assert set(th_plain) == set(th_hoist), (
        f'schema drift: plain-only={sorted(set(th_plain) - set(th_hoist))} '
        f'hoist-only={sorted(set(th_hoist) - set(th_plain))}')
    for k in DERIVED_KEYS:
        assert k in th_hoist, f'{k} missing from the recomb_data path'
        np.testing.assert_allclose(
            np.asarray(th_hoist[k]), np.asarray(th_plain[k]), rtol=0, atol=0,
            err_msg=f'{k} differs between the two paths (must be bit-identical)')
