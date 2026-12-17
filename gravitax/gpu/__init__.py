"""GRAVITAX GPU route: the end-to-end batched kernel route.

Modules: e2e_kernel (pre stage, gradsolve kernel call, post stage), mnu_two_launch (massive-neutrino two-launch driver),
pre_tangents (derivative inputs), pk_d1_problem (P(k) derivative problem), rec_tangents (recombination derivative kernel),
cosmo_pool (the shared cosmology batch), pk_p5 and pk_p5_tan (the five-phase P(k) kernel and its tangent form) and
pk_speed (the P(k) pre-stage), which gpu_pk_derivatives (gravitax.gpu_api_pk) runs; pk_route.py drives the same kernel outside
the public functions. Importing a module needs gradsolve (GPU extra); nothing here is imported by gravitax's
own import.
"""
