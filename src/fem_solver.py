"""
fem_solver.py
=============
P1 Lagrange Finite Element Method (FEM) solver for the 1D elliptic BVP:

    -d/dx[ a(x) * du/dx ] = f(x),   x in (0, 1)
    u(0) = u(1) = 0                  (homogeneous Dirichlet BCs)

Mathematical background
-----------------------
Weak formulation: find u in H^1_0(0,1) such that

    B(u,v) := int_0^1  a(x) u'(x) v'(x) dx  =  int_0^1 f(x) v(x) dx

for all v in H^1_0(0,1).  By Lax–Milgram, a unique solution exists
provided a(x) >= a_min > 0 a.e.

Discretisation: uniform mesh x_i = i*h, h = 1/(N+1), i = 0,...,N+1.
P1 hat-function basis {phi_i}.  Stiffness matrix and load vector assembled
via 2-point Gauss quadrature on each element [x_i, x_{i+1}].

Verified convergence (see tests/test_fem_convergence.py):
  ||u - u_h||_{L^2} = O(h^2)   (Aubin–Nitsche duality)
  ||u - u_h||_{H^1} = O(h)     (Cea's lemma)

References
----------
  Brenner & Scott, The Mathematical Theory of Finite Element Methods,
  3rd ed., Chapters 3–4.
"""

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


def solve_fem(a_func, f_func, N=150):
    """
    Solve -d/dx[a(x) du/dx] = f(x) on (0,1) with u(0)=u(1)=0
    using P1 FEM on a uniform mesh with N interior nodes.

    Parameters
    ----------
    a_func : callable
        Diffusion coefficient a : [0,1] -> R_{>0}.
    f_func : callable
        Right-hand side f : [0,1] -> R.
    N      : int
        Number of interior nodes.  Mesh spacing h = 1/(N+1).

    Returns
    -------
    x_nodes : ndarray, shape (N+2,)
        All mesh nodes including the two boundary nodes.
    u_full  : ndarray, shape (N+2,)
        FEM solution at all nodes (u[0] = u[N+1] = 0).
    K       : csr_matrix, shape (N, N)
        Interior stiffness matrix.
    F       : ndarray, shape (N,)
        Interior load vector.
    """
    n_total = N + 2
    h       = 1.0 / (N + 1)
    x_nodes = np.linspace(0.0, 1.0, n_total)

    # 2-point Gauss quadrature on the reference interval [-1, 1]
    gp  = np.array([-1.0 / np.sqrt(3.0),  1.0 / np.sqrt(3.0)])
    gw  = np.array([ 1.0,                  1.0])

    K = lil_matrix((N, N))
    F = np.zeros(N)

    for e in range(N + 1):                   # element index 0 .. N
        xL, xR = x_nodes[e], x_nodes[e + 1]

        # Map Gauss points to physical element
        x_phys = 0.5 * (xL + xR) + 0.5 * h * gp   # shape (2,)
        jac    = 0.5 * h

        a_g = np.array([a_func(xi) for xi in x_phys])  # a at quad pts
        f_g = np.array([f_func(xi) for xi in x_phys])  # f at quad pts

        # P1 shape function values on reference element
        phi1 = 0.5 * (1.0 - gp)   # phi_left
        phi2 = 0.5 * (1.0 + gp)   # phi_right

        # Derivatives w.r.t. x (constant on element)
        dphi1_dx = -1.0 / h
        dphi2_dx =  1.0 / h

        # 2x2 element stiffness
        k11 = np.sum(gw * a_g * dphi1_dx * dphi1_dx) * jac
        k12 = np.sum(gw * a_g * dphi1_dx * dphi2_dx) * jac
        k22 = np.sum(gw * a_g * dphi2_dx * dphi2_dx) * jac

        # 2-element load vector
        f1  = np.sum(gw * f_g * phi1) * jac
        f2  = np.sum(gw * f_g * phi2) * jac

        # Global assembly  (node e -> interior index e-1, node e+1 -> e)
        gi  = e - 1      # global row for left node  (-1 = boundary, skip)
        gj  = e          # global row for right node  (N = boundary, skip)

        if gi >= 0:
            K[gi, gi] += k11
            F[gi]     += f1
            if gj < N:
                K[gi, gj] += k12
        if gj < N:
            K[gj, gj] += k22
            F[gj]     += f2
            if gi >= 0:
                K[gj, gi] += k12   # symmetric

    K = csr_matrix(K)
    u_int  = spsolve(K, F)
    u_full = np.concatenate([[0.0], u_int, [0.0]])
    return x_nodes, u_full, K, F


def fem_solution_at_points(a_func, f_func, x_query, N=150):
    """
    Solve the PDE and return the FEM solution interpolated at x_query.

    Parameters
    ----------
    a_func  : callable
    f_func  : callable
    x_query : array_like   Points in [0,1] where u is needed.
    N       : int          FEM mesh resolution.

    Returns
    -------
    u_query : ndarray   FEM solution at x_query (linear interpolation).
    """
    x_nodes, u_full, _, _ = solve_fem(a_func, f_func, N=N)
    return np.interp(np.asarray(x_query, dtype=float), x_nodes, u_full)
