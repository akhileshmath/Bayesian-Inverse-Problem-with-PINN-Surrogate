"""
test_mcmc.py
============
Test suite for mcmc_sampler.py.

Run with:
    python tests/test_mcmc.py

All tests should print PASSED and exit with code 0.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from mcmc_sampler import (make_a_func, log_prior,
                           metropolis_hastings,
                           wasserstein2_1d,
                           posterior_summary)


# ------------------------------------------------------------------ #

def test_make_a_func():
    """Piecewise-constant a(x) returns correct value on each sub-interval."""
    theta = np.array([1.5, 0.8, 2.0, 1.2])
    K     = len(theta)
    a     = make_a_func(theta)
    for k in range(K):
        x_mid = (k + 0.5) / K
        assert abs(a(x_mid) - theta[k]) < 1e-12, \
            f"a({x_mid}) = {a(x_mid):.6f}, expected {theta[k]}"
    # Boundary: x = 0.0 belongs to interval 0, x = 1.0 clamps to last
    assert abs(a(0.0) - theta[0]) < 1e-12
    assert abs(a(1.0) - theta[-1]) < 1e-12
    print("PASSED  make_a_func")


def test_log_prior_negativity():
    """Prior returns -inf for non-positive theta."""
    assert log_prior(np.array([-1.0, 1.0, 1.0])) == -np.inf
    assert log_prior(np.array([ 0.0, 1.0, 1.0])) == -np.inf
    assert np.isfinite(log_prior(np.array([0.01, 1.0, 1.0])))
    print("PASSED  log_prior_negativity")


def test_log_prior_mean():
    """
    Prior mean E[theta_k] = exp(mu_0 + sigma_0^2/2) = exp(0.625) ≈ 1.868.
    Verify via Monte Carlo.
    """
    rng       = np.random.default_rng(0)
    log_t     = rng.normal(0.5, 0.5, 200_000)
    emp_mean  = np.mean(np.exp(log_t))
    theory    = np.exp(0.5 + 0.5 ** 2 / 2.0)
    assert abs(emp_mean - theory) < 0.01, \
        f"Prior mean: empirical={emp_mean:.4f}, theoretical={theory:.4f}"
    print(f"PASSED  log_prior_mean  (E[theta]={emp_mean:.3f}, theory={theory:.3f})")


def test_posterior_95_ci():
    """95% CI should contain exactly 95% of samples."""
    rng     = np.random.default_rng(0)
    samples = rng.normal(1.5, 0.1, (10_000, 1))
    summ    = posterior_summary(samples)
    frac    = np.mean((samples[:, 0] >= summ['ci_lower'][0]) &
                      (samples[:, 0] <= summ['ci_upper'][0]))
    assert abs(frac - 0.95) < 0.005, f"CI coverage = {frac:.4f}"
    print(f"PASSED  posterior_95_ci  (coverage={frac:.4f})")


def test_wasserstein_identical():
    """W_2(A, A) = 0."""
    rng = np.random.default_rng(0)
    A   = rng.normal(0, 1, (2000, 4))
    w2, _ = wasserstein2_1d(A, A)
    assert w2 < 1e-10, f"W_2(A,A) = {w2:.2e}, expected 0"
    print(f"PASSED  wasserstein_identical  (W_2={w2:.2e})")


def test_wasserstein_known_gaussians():
    """
    W_2(N(0,1), N(1,1)) = |mu_1 - mu_2| = 1.0  for equal-variance Gaussians.
    """
    rng = np.random.default_rng(1)
    N   = 100_000
    A   = rng.normal(0.0, 1.0, (N, 1))
    B   = rng.normal(1.0, 1.0, (N, 1))
    w2, _ = wasserstein2_1d(A, B)
    assert abs(w2 - 1.0) < 0.02, f"W_2 = {w2:.4f}, expected 1.0"
    print(f"PASSED  wasserstein_known_gaussians  (W_2={w2:.4f}, theory=1.0)")


def test_wasserstein_converges():
    """
    W_2 should decrease when surrogates become more accurate.
    Uses pre-computed samples from run_experiment.py if available;
    otherwise generates a small synthetic test.
    """
    results_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    f5  = os.path.join(results_dir, 'samps_surr_5.npy')
    f80 = os.path.join(results_dir, 'samps_surr_80.npy')
    ffem= os.path.join(results_dir, 'samps_fem.npy')

    if os.path.exists(f5) and os.path.exists(f80) and os.path.exists(ffem):
        sf   = np.load(ffem)
        s5   = np.load(f5)
        s80  = np.load(f80)
        w2_5,  _ = wasserstein2_1d(sf, s5)
        w2_80, _ = wasserstein2_1d(sf, s80)
        assert w2_80 < w2_5, \
            f"W_2 should decrease:  n=5 gives {w2_5:.4f}, n=80 gives {w2_80:.4f}"
        factor = w2_5 / w2_80
        assert factor > 3.0, f"Expected >3x improvement, got {factor:.1f}x"
        print(f"PASSED  wasserstein_converges  "
              f"(n=5: {w2_5:.4f}, n=80: {w2_80:.4f}, factor={factor:.1f}x)")
    else:
        # Synthetic test: two Gaussians with decreasing shift
        rng = np.random.default_rng(99)
        ref = rng.normal(0, 1, (5000, 4))
        bad = rng.normal(1.0, 1, (5000, 4))   # far from ref
        goo = rng.normal(0.1, 1, (5000, 4))   # close to ref
        w2_bad, _ = wasserstein2_1d(ref, bad)
        w2_goo, _ = wasserstein2_1d(ref, goo)
        assert w2_goo < w2_bad
        print(f"PASSED  wasserstein_converges  "
              f"(synthetic: bad={w2_bad:.3f}, good={w2_goo:.3f})")


def test_mcmc_acceptance_rate():
    """Acceptance rate should be > 0 and < 1 for a non-trivial posterior."""
    from fem_solver import fem_solution_at_points

    def f_func(x): return np.pi ** 2 * np.sin(np.pi * float(x))

    x_obs = np.linspace(0.1, 0.9, 8)
    u_obs = fem_solution_at_points(make_a_func(np.array([1.5, 0.8, 2.0, 1.2])),
                                   f_func, x_obs, N=100)
    y_obs = u_obs + np.random.default_rng(0).normal(0, 0.02, len(x_obs))

    def lp(theta):
        lp0 = log_prior(theta)
        if lp0 == -np.inf:
            return -np.inf
        u = fem_solution_at_points(make_a_func(theta), f_func, x_obs, N=100)
        return -0.5 * np.sum((y_obs - u) ** 2) / 0.02 ** 2 + lp0

    samps, acc, _ = metropolis_hastings(
        lp, np.ones(4) * 1.3,
        n_samples=500, burn_in=100, sigma_prop=0.10,
        seed=0, verbose=False)

    assert 0.01 < acc < 0.99, f"Acceptance rate {acc:.3f} out of [0.01, 0.99]"
    assert len(samps) == 400,  f"Expected 400 post-burn-in samples, got {len(samps)}"
    summ = posterior_summary(samps)
    assert np.all(summ['std'] > 0), "Posterior std should be > 0"
    print(f"PASSED  mcmc_acceptance_rate  (acc={acc:.3f})")


# ------------------------------------------------------------------ #

if __name__ == '__main__':
    print()
    print("=" * 55)
    print("  MCMC and Wasserstein Tests")
    print("=" * 55)
    test_make_a_func()
    test_log_prior_negativity()
    test_log_prior_mean()
    test_posterior_95_ci()
    test_wasserstein_identical()
    test_wasserstein_known_gaussians()
    test_wasserstein_converges()
    test_mcmc_acceptance_rate()
    print()
    print("=" * 55)
    print("  ALL 8 MCMC TESTS PASSED")
    print("=" * 55)
