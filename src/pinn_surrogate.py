"""
pinn_surrogate.py
=================
Physics-Informed Neural Network (PINN) for the 1D elliptic BVP:

    -d/dx[ a(x) du/dx ] = f(x),   x in (0,1),   u(0) = u(1) = 0.

Architecture:  fully-connected tanh MLP  1 -> H -> H -> 1
               (default H = 8, small enough for pure-NumPy training)

Exact automatic differentiation
--------------------------------
Rather than finite differences, u'(x) and u''(x) are propagated analytically
through the tanh layers via the chain rule.

For hidden layer l (activation sigma = tanh):

    z^(l)      = W^(l) a^(l-1) + b^(l)
    a^(l)      = tanh(z^(l))

    da^(l)/dx  = sech^2(z^(l)) * (W^(l) da^(l-1)/dx)

    d^2a^(l)/dx^2 = sech^2(z^(l))  * (W^(l) d^2a^(l-1)/dx^2)
                  + (-2 tanh sech^2)(z^(l)) * (W^(l) da^(l-1)/dx)^2

For the linear output layer u = W^(L) a^(L-1) + b^(L):

    du/dx   = W^(L) da^(L-1)/dx
    d^2u/dx^2 = W^(L) d^2a^(L-1)/dx^2

This gives EXACT PDE residuals:
    r(x) = -( a'(x) u'(x) + a(x) u''(x) ) - f(x)

where a'(x) uses a simple central finite difference on the given a_func.

Training
--------
Loss = (1/N_r) sum_i r(x_i)^2  +  lambda_bc * (u(0)^2 + u(1)^2)

Gradients of the loss w.r.t. each parameter are computed by central finite
differences on each weight/bias individually (parameter-space FD).  For the
small networks used here (H=8, ~150 parameters), this is fast enough.

Adam optimiser is implemented from scratch in NumPy.

Note on purpose
---------------
The PINN module is included to demonstrate the analytical derivative
propagation technique.  The main surrogate used in the Bayesian inversion
experiment is the Nadaraya-Watson kernel surrogate (mcmc_sampler.py), which
is faster to train and has a simpler convergence analysis.  The PINN can be
optionally substituted as the forward model in run_experiment.py.
"""

import numpy as np


# ------------------------------------------------------------------ #
#  Network utilities                                                  #
# ------------------------------------------------------------------ #

def init_weights(layers, seed=42):
    """
    Xavier (Glorot) initialisation.

    Parameters
    ----------
    layers : sequence of int   e.g. [1, 8, 8, 1]
    seed   : int

    Returns
    -------
    params : list of dict  {'W': ndarray, 'b': ndarray}
    """
    rng    = np.random.default_rng(seed)
    params = []
    for i in range(len(layers) - 1):
        fan_in, fan_out = layers[i], layers[i + 1]
        scale = np.sqrt(2.0 / (fan_in + fan_out))
        params.append({
            'W': rng.normal(0.0, scale, (fan_out, fan_in)),
            'b': np.zeros(fan_out),
        })
    return params


def forward_with_derivs(x_scalar, params):
    """
    Forward pass for a single scalar x.
    Returns (u, du/dx, d^2u/dx^2) computed exactly via chain rule.

    Parameters
    ----------
    x_scalar : float
    params   : list of dict {'W', 'b'}

    Returns
    -------
    u, u_x, u_xx : floats
    """
    a   = np.array([float(x_scalar)])
    da  = np.array([1.0])
    d2a = np.array([0.0])

    for i, layer in enumerate(params):
        W, b = layer['W'], layer['b']
        z    = W @ a + b

        if i < len(params) - 1:               # hidden layer: tanh
            th   = np.tanh(z)
            s2   = 1.0 - th ** 2              # sech^2(z)
            ds2  = -2.0 * th * s2             # d(sech^2)/dz

            Wda  = W @ da
            new_d2a = s2 * (W @ d2a) + ds2 * (Wda ** 2)
            new_da  = s2 * Wda
            new_a   = th
        else:                                  # output layer: linear
            new_a   = z
            new_da  = W @ da
            new_d2a = W @ d2a

        a, da, d2a = new_a, new_da, new_d2a

    return float(a[0]), float(da[0]), float(d2a[0])


def forward_batch(x_arr, params):
    """Evaluate u_nn(x) for every x in x_arr (1-D array)."""
    return np.array([forward_with_derivs(xi, params)[0]
                     for xi in np.asarray(x_arr)])


def pinn_solution_at_points(params, x_obs):
    """Convenience wrapper: evaluate trained PINN at x_obs."""
    return forward_batch(x_obs, params)


# ------------------------------------------------------------------ #
#  PDE residual                                                       #
# ------------------------------------------------------------------ #

def pde_residual_batch(x_arr, a_func, f_func, params, h_fd=1e-5):
    """
    Compute PDE residuals r(x) = -d/dx[a(x) u'(x)] - f(x)
    at all x in x_arr.

    u' and u'' are exact (from forward_with_derivs).
    a'(x) uses central FD on the provided a_func.

    Parameters
    ----------
    x_arr  : ndarray, shape (M,)
    a_func : callable
    f_func : callable
    params : PINN parameters
    h_fd   : float   Step for FD approximation of a'(x).

    Returns
    -------
    residuals : ndarray, shape (M,)
    """
    out = np.empty(len(x_arr))
    for i, x in enumerate(x_arr):
        _, u_x, u_xx = forward_with_derivs(x, params)
        a_val = float(a_func(x))
        a_x   = (float(a_func(x + h_fd)) - float(a_func(x - h_fd))) / (2.0 * h_fd)
        out[i] = -(a_x * u_x + a_val * u_xx) - float(f_func(x))
    return out


# ------------------------------------------------------------------ #
#  Gradient of loss w.r.t. parameters (central FD on params)         #
# ------------------------------------------------------------------ #

def compute_loss_and_grad(params, x_coll, a_func, f_func,
                          lam_bc=100.0, eps=5e-5):
    """
    Compute total PINN loss and its gradient w.r.t. all parameters.

    Loss = (1/N) sum_i r(x_i)^2  +  lam_bc * (u(0)^2 + u(1)^2)

    Gradient: central FD on each weight and bias individually.

    Parameters
    ----------
    params  : list of dict {'W', 'b'}
    x_coll  : ndarray, collocation points in (0,1)
    a_func  : callable
    f_func  : callable
    lam_bc  : float   BC penalty weight
    eps     : float   FD step size

    Returns
    -------
    loss   : float
    l_pde  : float   PDE component of loss
    l_bc   : float   BC component of loss
    grads  : list of dict {'W', 'b'}   same structure as params
    """
    res   = pde_residual_batch(x_coll, a_func, f_func, params)
    l_pde = float(np.mean(res ** 2))
    u0    = forward_with_derivs(0.0, params)[0]
    u1    = forward_with_derivs(1.0, params)[0]
    l_bc  = u0 ** 2 + u1 ** 2
    loss  = l_pde + lam_bc * l_bc

    grads = [{'W': np.zeros_like(p['W']), 'b': np.zeros_like(p['b'])}
             for p in params]

    for li in range(len(params)):
        # --- W gradient ---
        for i in range(params[li]['W'].shape[0]):
            for j in range(params[li]['W'].shape[1]):
                params[li]['W'][i, j] += eps
                rp   = pde_residual_batch(x_coll, a_func, f_func, params)
                u0p  = forward_with_derivs(0.0, params)[0]
                u1p  = forward_with_derivs(1.0, params)[0]
                params[li]['W'][i, j] -= 2.0 * eps
                rm   = pde_residual_batch(x_coll, a_func, f_func, params)
                u0m  = forward_with_derivs(0.0, params)[0]
                u1m  = forward_with_derivs(1.0, params)[0]
                params[li]['W'][i, j] += eps           # restore

                dpde = float(np.mean((rp ** 2 - rm ** 2) / (2.0 * eps)))
                dbc  = ((u0p**2 - u0m**2) + (u1p**2 - u1m**2)) / (2.0 * eps)
                grads[li]['W'][i, j] = dpde + lam_bc * dbc

        # --- b gradient ---
        for i in range(params[li]['b'].shape[0]):
            params[li]['b'][i] += eps
            rp   = pde_residual_batch(x_coll, a_func, f_func, params)
            u0p  = forward_with_derivs(0.0, params)[0]
            u1p  = forward_with_derivs(1.0, params)[0]
            params[li]['b'][i] -= 2.0 * eps
            rm   = pde_residual_batch(x_coll, a_func, f_func, params)
            u0m  = forward_with_derivs(0.0, params)[0]
            u1m  = forward_with_derivs(1.0, params)[0]
            params[li]['b'][i] += eps                  # restore

            dpde = float(np.mean((rp ** 2 - rm ** 2) / (2.0 * eps)))
            dbc  = ((u0p**2 - u0m**2) + (u1p**2 - u1m**2)) / (2.0 * eps)
            grads[li]['b'][i] = dpde + lam_bc * dbc

    return loss, l_pde, l_bc, grads


# ------------------------------------------------------------------ #
#  Training (Adam optimiser, implemented in NumPy)                    #
# ------------------------------------------------------------------ #

def train_pinn(a_func, f_func,
               layers=(1, 8, 8, 1),
               n_colloc=25,
               n_epochs=600,
               lr=8e-3,
               lam_bc=200.0,
               seed=42,
               verbose=True):
    """
    Train a PINN to solve -d/dx[a(x) u'(x)] = f(x), u(0)=u(1)=0.

    Uses Adam optimiser with analytical PDE residuals and parameter-space
    central FD gradients.

    Parameters
    ----------
    a_func   : callable   Diffusion coefficient.
    f_func   : callable   Right-hand side.
    layers   : tuple      Network architecture, e.g. (1, 8, 8, 1).
    n_colloc : int        Number of interior collocation points.
    n_epochs : int        Training epochs.
    lr       : float      Adam learning rate.
    lam_bc   : float      BC penalty weight.
    seed     : int
    verbose  : bool       Print loss every 100 epochs.

    Returns
    -------
    params  : list of dict   Trained network parameters.
    history : dict           {'loss', 'l_pde', 'l_bc'} lists per epoch.
    """
    params  = init_weights(list(layers), seed=seed)
    x_coll  = np.linspace(0.025, 0.975, n_colloc)

    # Adam state
    m_W = [np.zeros_like(p['W']) for p in params]
    v_W = [np.zeros_like(p['W']) for p in params]
    m_b = [np.zeros_like(p['b']) for p in params]
    v_b = [np.zeros_like(p['b']) for p in params]
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

    history = {'loss': [], 'l_pde': [], 'l_bc': []}

    for epoch in range(1, n_epochs + 1):
        loss, l_pde, l_bc, grads = compute_loss_and_grad(
            params, x_coll, a_func, f_func, lam_bc)

        history['loss'].append(loss)
        history['l_pde'].append(l_pde)
        history['l_bc'].append(l_bc)

        if verbose and epoch % 100 == 0:
            print(f"    Epoch {epoch:4d}/{n_epochs} | "
                  f"Loss={loss:.3e} | PDE={l_pde:.3e} | BC={l_bc:.3e}")

        for li in range(len(params)):
            m_W[li] = beta1 * m_W[li] + (1 - beta1) * grads[li]['W']
            v_W[li] = beta2 * v_W[li] + (1 - beta2) * grads[li]['W'] ** 2
            m_b[li] = beta1 * m_b[li] + (1 - beta1) * grads[li]['b']
            v_b[li] = beta2 * v_b[li] + (1 - beta2) * grads[li]['b'] ** 2

            mW_hat = m_W[li] / (1.0 - beta1 ** epoch)
            vW_hat = v_W[li] / (1.0 - beta2 ** epoch)
            mb_hat = m_b[li] / (1.0 - beta1 ** epoch)
            vb_hat = v_b[li] / (1.0 - beta2 ** epoch)

            params[li]['W'] -= lr * mW_hat / (np.sqrt(vW_hat) + adam_eps)
            params[li]['b'] -= lr * mb_hat / (np.sqrt(vb_hat) + adam_eps)

    return params, history
