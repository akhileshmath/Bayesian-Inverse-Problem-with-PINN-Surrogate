"""
mcmc_sampler.py
===============
Bayesian inverse problem tools for recovering the diffusion coefficient
a(x) in  -d/dx[a(x) du/dx] = f(x)  from noisy observations of u.

Contents
--------
  make_a_func        -- piecewise-constant a(x) from parameter vector theta
  log_prior          -- log-normal prior on theta (ensures positivity)
  metropolis_hastings-- random-walk MH MCMC sampler in log-space
  build_nw_surrogate -- Nadaraya-Watson kernel regression surrogate
  wasserstein2_1d    -- empirical W_2 distance on 1-D marginals
  posterior_summary  -- mean, std, 95% CI from samples

Bayesian formulation
--------------------
Parameter:  theta = (theta_1, ..., theta_K)  in R_{>0}^K
            theta_k = value of a(x) on sub-interval I_k = [(k-1)/K, k/K)

Prior:      theta_k ~ LogNormal(mu_0, sigma_0^2) i.i.d.
            => log theta_k ~ N(mu_0, sigma_0^2)
            mu_0 = 0.5,  sigma_0 = 0.5
            Prior mean E[theta_k] = exp(mu_0 + sigma_0^2/2) ≈ 1.87

Likelihood: y_i | theta ~ N( u(x_i; theta), sigma_n^2 ) i.i.d.
            => log p(y|theta) = -1/(2 sigma_n^2) sum_i (y_i - u_i)^2

MCMC proposal (log-space random walk):
            log theta'_k = log theta_k + eps_k,   eps_k ~ N(0, sigma_p^2)
            This proposal is symmetric => MH acceptance = min(1, pi'/pi)

Reference
---------
  Stuart (2010), "Inverse problems: A Bayesian perspective,"
  Acta Numerica 19, 451–559.
"""

import numpy as np


# ------------------------------------------------------------------ #
#  Piecewise-constant diffusion coefficient                           #
# ------------------------------------------------------------------ #

def make_a_func(theta):
    """
    Return callable a(x) for piecewise-constant coefficient.

    a(x) = theta[k]  for x in [k/K, (k+1)/K),  k = 0,...,K-1.
    At x = 1 (right boundary) the last value theta[K-1] is used.

    Parameters
    ----------
    theta : array_like, shape (K,)   Positive values.

    Returns
    -------
    a : callable   a(scalar_x) -> float
    """
    theta = np.asarray(theta, dtype=float)
    K     = len(theta)

    def a(x):
        k = int(float(x) * K)
        k = min(k, K - 1)          # clamp for x == 1.0
        return float(theta[k])

    return a


# ------------------------------------------------------------------ #
#  Log-prior                                                          #
# ------------------------------------------------------------------ #

def log_prior(theta, mu_log=0.5, sigma_log=0.5):
    """
    Log-normal prior: log p(theta) for theta_k ~ LogNormal(mu_log, sigma_log^2).

    log p(theta) = sum_k [ -(log theta_k - mu_log)^2 / (2 sigma_log^2)
                           - log theta_k                     <- Jacobian
                           - log sigma_log ]                 <- constant

    Parameters
    ----------
    theta     : array_like
    mu_log    : float   Mean of log theta  (default 0.5)
    sigma_log : float   Std  of log theta  (default 0.5)

    Returns
    -------
    lp : float   (-inf if any theta_k <= 0)
    """
    theta = np.asarray(theta, dtype=float)
    if np.any(theta <= 0.0):
        return -np.inf
    log_t = np.log(theta)
    lp    = -np.sum((log_t - mu_log) ** 2) / (2.0 * sigma_log ** 2)
    lp   -= np.sum(log_t)           # Jacobian of log-normal
    return float(lp)


# ------------------------------------------------------------------ #
#  Metropolis-Hastings MCMC                                           #
# ------------------------------------------------------------------ #

def metropolis_hastings(log_post_fn, theta_init, n_samples=3000,
                        burn_in=600, sigma_prop=0.10, seed=42,
                        verbose=False):
    """
    Random-walk Metropolis-Hastings sampler in log-space.

    Proposal:  log theta' = log theta + eps,   eps ~ N(0, sigma_prop^2 I)
    The proposal is symmetric, so the Hastings ratio is 1 and the
    acceptance probability reduces to  min(1, exp(lp' - lp)).

    Parameters
    ----------
    log_post_fn : callable(theta) -> float
        Log-posterior (or any unnormalised log-density).
    theta_init  : ndarray, shape (K,)
        Starting point.  Must give finite log-posterior.
    n_samples   : int   Total MH steps (including burn-in).
    burn_in     : int   Steps to discard at the start.
    sigma_prop  : float Proposal std in log-space.
    seed        : int   RNG seed for reproducibility.
    verbose     : bool  Print progress every 500 steps.

    Returns
    -------
    samples     : ndarray, shape (n_kept, K)
                  Post-burn-in samples.  n_kept = n_samples - burn_in.
    accept_rate : float   Overall acceptance rate.
    lp_trace    : ndarray, shape (n_samples,)
                  Log-posterior value at every step.
    """
    rng        = np.random.default_rng(seed)
    K          = len(theta_init)
    theta_cur  = np.array(theta_init, dtype=float)
    lp_cur     = log_post_fn(theta_cur)

    if not np.isfinite(lp_cur):
        raise ValueError("log_post_fn(theta_init) is not finite. "
                         "Check that theta_init is in the prior support.")

    all_samples = np.empty((n_samples, K))
    lp_trace    = np.empty(n_samples)
    n_accept    = 0

    for i in range(n_samples):
        # Propose in log-space
        log_theta_prop = np.log(theta_cur) + rng.normal(0.0, sigma_prop, K)
        theta_prop     = np.exp(log_theta_prop)

        lp_prop    = log_post_fn(theta_prop)
        log_alpha  = lp_prop - lp_cur         # log acceptance ratio

        if np.log(rng.uniform()) < log_alpha:
            theta_cur = theta_prop
            lp_cur    = lp_prop
            n_accept += 1

        all_samples[i] = theta_cur
        lp_trace[i]    = lp_cur

        if verbose and (i + 1) % 500 == 0:
            rate = n_accept / (i + 1)
            print(f"    Step {i+1:5d}/{n_samples} | "
                  f"log-post = {lp_cur:8.3f} | accept = {rate:.3f}")

    accept_rate = n_accept / n_samples
    samples     = all_samples[burn_in:]
    return samples, accept_rate, lp_trace


# ------------------------------------------------------------------ #
#  Nadaraya-Watson kernel surrogate                                   #
# ------------------------------------------------------------------ #

def build_nw_surrogate(fem_forward_fn, theta_bounds_low, theta_bounds_high,
                       x_obs, n_train=80, bandwidth=0.5, seed=7):
    """
    Build a Nadaraya-Watson kernel regression surrogate for the forward map
        theta  ->  u(x_obs; theta).

    The surrogate is:
        hat_u(theta) = sum_j K_h(theta, theta_j) * u_j
                       ---------------------------------
                       sum_j K_h(theta, theta_j)

    where  K_h(a, b) = exp(-||a - b||^2 / h^2).

    Parameters
    ----------
    fem_forward_fn   : callable(theta) -> u_pred (ndarray, shape (N_obs,))
    theta_bounds_low : array_like, shape (K,)   Lower bounds for training samples.
    theta_bounds_high: array_like, shape (K,)   Upper bounds.
    x_obs            : ndarray, shape (N_obs,)  Observation locations.
    n_train          : int    Number of FEM training evaluations.
    bandwidth        : float  Kernel bandwidth h.
    seed             : int

    Returns
    -------
    surrogate_fn : callable(theta) -> u_pred (ndarray, shape (N_obs,))
    surr_err     : float   Relative L^2 error at theta_true (diagnostic only;
                            requires theta_true to be in [low, high]).
    theta_train  : ndarray, shape (n_train, K)  Training parameter values.
    U_train      : ndarray, shape (n_train, N_obs)  Corresponding FEM solutions.
    """
    rng = np.random.default_rng(seed)
    K   = len(theta_bounds_low)

    theta_train = rng.uniform(
        low  = theta_bounds_low,
        high = theta_bounds_high,
        size = (n_train, K)
    )
    U_train = np.zeros((n_train, len(x_obs)))
    for i, th in enumerate(theta_train):
        U_train[i] = fem_forward_fn(th)

    def surrogate_fn(theta):
        theta = np.asarray(theta, dtype=float)
        diff  = theta_train - theta[None, :]          # (n_train, K)
        sq_d  = np.sum(diff ** 2, axis=1) / bandwidth ** 2
        w     = np.exp(-sq_d)
        w_sum = w.sum()
        if w_sum < 1e-30:
            # Fallback: use nearest neighbour
            w = np.zeros(n_train)
            w[np.argmin(sq_d * bandwidth ** 2)] = 1.0
            w_sum = 1.0
        return (U_train.T @ w) / w_sum               # (N_obs,)

    # Surrogate accuracy diagnostic (evaluated after construction)
    surr_err = None    # caller can compute if needed
    return surrogate_fn, surr_err, theta_train, U_train


# ------------------------------------------------------------------ #
#  Wasserstein-2 distance (1-D marginals)                            #
# ------------------------------------------------------------------ #

def wasserstein2_1d(samples_A, samples_B):
    """
    Compute empirical Wasserstein-2 distance on each 1-D marginal.

    For the k-th marginal, the W_2 distance between two empirical
    distributions of equal size N is:

        W_2(mu_k, nu_k) = sqrt( (1/N) sum_i (sort(A_k)_i - sort(B_k)_i)^2 )

    which is the exact solution to the 1-D optimal transport problem.

    If the two sample sets have different sizes, the smaller is subsampled
    without replacement to match.

    Parameters
    ----------
    samples_A : ndarray, shape (N_A, K)
    samples_B : ndarray, shape (N_B, K)

    Returns
    -------
    w2_mean : float       Mean W_2 over all K marginals.
    w2_dims : ndarray (K,)  W_2 for each individual marginal.
    """
    N = min(len(samples_A), len(samples_B))
    K = samples_A.shape[1]

    rng   = np.random.default_rng(0)
    idx_A = rng.choice(len(samples_A), N, replace=False)
    idx_B = rng.choice(len(samples_B), N, replace=False)
    A     = samples_A[idx_A]
    B     = samples_B[idx_B]

    w2_dims = np.array([
        np.sqrt(np.mean((np.sort(A[:, k]) - np.sort(B[:, k])) ** 2))
        for k in range(K)
    ])
    return float(np.mean(w2_dims)), w2_dims


# ------------------------------------------------------------------ #
#  Posterior summary statistics                                       #
# ------------------------------------------------------------------ #

def posterior_summary(samples):
    """
    Compute posterior mean, std, and 95% credible interval from samples.

    Parameters
    ----------
    samples : ndarray, shape (N, K)

    Returns
    -------
    dict with keys 'mean', 'std', 'ci_lower', 'ci_upper'
    """
    return {
        'mean'    : np.mean(samples,      axis=0),
        'std'     : np.std(samples,       axis=0),
        'ci_lower': np.percentile(samples,  2.5, axis=0),
        'ci_upper': np.percentile(samples, 97.5, axis=0),
    }
