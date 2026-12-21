"""PLACEHOLDER for sections 1-3 (lane 1): a stub `forward` and a plain LM/OE loop, so that
the lane-2 harness, cache and figures run end to end before the real forward model lands.

Everything here is replaced by lane 1's notebook sections.  The stub spectrum is an
analytic absorption line, not a radiative-transfer model, and its "cost" is synthetic:
the counters mimic the shape of a real run (plain iteration converges in more non-LTE
iterations than ALI) so the figures have something to show.  Do not read physics into it.

The interface the harness relies on:

- ``forward(x, rt_solver, acceleration) -> (spectrum, counters)`` with the keys of
  `single_spectrum.COST_KINDS`;
- ``retrieve(f, jacobian, y, sigma, x_prior, sigma_prior, on_step=None) -> dict`` with
  ``x_hat``, ``covariance``, ``cost`` (after every accepted LM step, starting with the prior
  state) and ``converged``; ``on_step(cost)`` is called after every accepted step.
"""

from __future__ import annotations

import time

import numpy as np

# x = (ln Q, ln a, ln b, v0 [m/s], ln c [m]) -- the state vector of the round
STUB_TRUTH = np.array([np.log(5e25), np.log(0.8), np.log(0.5), 600.0, np.log(3.0e4)])
STUB_ITERATIONS = {"none": 35, "ali": 7}        # synthetic non-LTE iterations per solve
STUB_SECONDS_PER_ITERATION = {"local": 0.004, "spherical": 0.02}
STUB_FORMAL_SECONDS = {"local": 0.003, "spherical": 0.012}

_VELOCITY = None


def set_velocity(velocity_m_s):
    """The velocity axis [m/s] the stub spectrum is evaluated on."""

    global _VELOCITY
    _VELOCITY = np.asarray(velocity_m_s, dtype=float)


def _burn(seconds):
    """Spend `seconds` of CPU, so the synthetic timings are real wall time."""

    t0 = time.perf_counter()
    a = np.ones(2000)
    while time.perf_counter() - t0 < seconds:
        a = np.sqrt(a + 1.0)


def forward(x, rt_solver, acceleration):
    """An absorption line against the nucleus continuum, with synthetic cost counters."""

    ln_q, ln_a, ln_b, v0, ln_c = x
    v = _VELOCITY
    depth = -8.0 * (np.exp(ln_q) / 5e25) ** 0.5                      # K, deeper for more water
    width = 300.0 * np.exp(ln_a) + 200.0 * np.exp(ln_b)                # m/s, the "temperature"
    shift = -0.35 * v0                                                  # m/s, outflow towards us
    wing = 1.0 + 0.3 * (np.exp(ln_c) / 3.0e4 - 1.0)                     # the acceleration scale
    line = depth * np.exp(-0.5 * ((v - shift) / width) ** 2) * (1 + 0.1 * np.exp(-np.abs(v) / (width * wing)))
    n_iter = STUB_ITERATIONS[acceleration]
    t_rt = n_iter * STUB_SECONDS_PER_ITERATION[rt_solver]
    t_se = n_iter * 0.001
    t_formal = STUB_FORMAL_SECONDS[rt_solver]
    _burn(t_rt + t_se + t_formal)
    counters = dict(nonlte_solves=1, iterations=n_iter, t_rt=t_rt, t_se=t_se, t_formal=t_formal)
    return line, counters


def retrieve(f, jacobian, y, sigma, x_prior, sigma_prior, on_step=None, *, max_steps=25,
             gamma0=1.0, tol=0.05):
    """Rodgers optimal estimation with Levenberg-Marquardt damping (placeholder).

    The loop calls only ``jacobian(x)`` for derivatives (rule a).  It stops when the step is
    below `tol` of the prior width in every parameter, or after `max_steps`.
    """

    y = np.asarray(y, dtype=float)
    x_a = np.asarray(x_prior, dtype=float)
    S_a_inv = np.diag(1.0 / np.asarray(sigma_prior, dtype=float) ** 2)
    S_e_inv = np.eye(y.size) / float(sigma) ** 2

    def cost(x, yx):
        r = y - yx
        d = x - x_a
        return float(r @ S_e_inv @ r + d @ S_a_inv @ d)

    x = x_a.copy()
    yx = f(x)
    J = cost(x, yx)
    trace = [J]
    gamma = gamma0
    converged = False
    for _ in range(max_steps):
        K = jacobian(x)
        A = K.T @ S_e_inv @ K + S_a_inv
        g = K.T @ S_e_inv @ (y - yx) - S_a_inv @ (x - x_a)
        while True:
            dx = np.linalg.solve(A + gamma * np.diag(np.diag(A)), g)
            x_new = x + dx
            y_new = f(x_new)
            J_new = cost(x_new, y_new)
            if J_new < J:
                gamma = max(gamma / 3.0, 1e-6)
                break
            gamma *= 4.0
            if gamma > 1e8:
                break
        if J_new >= J:
            break
        x, yx, J = x_new, y_new, J_new
        trace.append(J)
        if on_step is not None:
            on_step(J)
        if np.all(np.abs(dx) < tol * np.asarray(sigma_prior)):
            converged = True
            break
    K = jacobian(x)
    covariance = np.linalg.inv(K.T @ S_e_inv @ K + S_a_inv)
    return dict(x_hat=x, covariance=covariance, cost=np.asarray(trace), converged=converged)
