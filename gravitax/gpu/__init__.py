"""GRAVITAX GPU route: the end-to-end batched kernel route.

Modules: e2e_kernel (pre stage, gradsolve kernel call, post stage), mnu_two_launch (massive-neutrino two-launch driver),
pre_tangents (derivative inputs), pk_d1_problem (P(k) derivative problem), rec_tangents (recombination derivative kernel),
cosmo_pool (the shared cosmology batch), pk_p5 and pk_speed (the P(k) route's kernel and pre-stage
options, opt-in; driver gravitax/gpu/pk_route.py). Importing a module needs gradsolve (GPU extra); nothing here is imported by gravitax's
own import.
"""
