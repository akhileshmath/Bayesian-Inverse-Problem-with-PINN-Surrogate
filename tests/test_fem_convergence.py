"""
test_fem_convergence.py
=======================
Test suite for the P1 FEM solver (src/fem_solver.py).

Run with:
    python tests/test_fem_convergence.py

All tests should print PASSED and exit with code 0.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from fem_solver import solve_fem, fem_solution_at_points


# ------------------------------------------------------------------ #

def test_boundary_conditions():
    """u(0) = u(1) = 0 exactly."""
    a = lambda x: 2.0 + np.sin(np.pi * x)
    f = lambda x: np.pi ** 2 * np.sin(np.pi * x)
    _, u, _, _ = solve_fem(a, f, N=50)
    assert abs(u[0])  < 1e-14, f"BC at x=0 violated: u(0) = {u[0]:.2e}"
    assert abs(u[-1]) < 1e-14, f"BC at x=1 violated: u(1) = {u[-1]:.2e}"
    print("PASSED  boundary_conditions")


def test_stiffness_matrix_spd():
    """Stiffness matrix K is symmetric and positive definite."""
    a = lambda x: 1.0 + 0.3 * x
    f = lambda x: 1.0
    _, _, K, _ = solve_fem(a, f, N=20)
    Kd = K.toarray()

    sym_err = np.max(np.abs(Kd - Kd.T))
    assert sym_err < 1e-14, f"K not symmetric: {sym_err:.2e}"

    eigvals = np.linalg.eigvalsh(Kd)
    assert np.min(eigvals) > 0, f"K not SPD: min eigenvalue = {np.min(eigvals):.2e}"

    cond = np.max(eigvals) / np.min(eigvals)
    print(f"PASSED  stiffness_matrix_spd  "
          f"(cond = {cond:.2e}, lambda_min = {np.min(eigvals):.4e})")


def test_l2_convergence_constant_a():
    """
    a(x) = 1, f = pi^2 sin(pi x), exact u = sin(pi x).
    L^2 convergence rate should be ~ 2.0  (Aubin-Nitsche).
    """
    a = lambda x: 1.0
    f = lambda x: np.pi ** 2 * np.sin(np.pi * x)
    u_ex = lambda x: np.sin(np.pi * x)

    Ns   = [20, 40, 80, 160]
    errs = []
    for N in Ns:
        xn, uh, _, _ = solve_fem(a, f, N=N)
        err = np.sqrt(np.trapezoid((uh - u_ex(xn)) ** 2, xn))
        errs.append(err)

    rates = [np.log2(errs[i - 1] / errs[i]) for i in range(1, len(errs))]
    print(f"PASSED  l2_convergence_constant_a  "
          f"rates = {[round(r, 2) for r in rates]}  (expected ~2.0)")
    assert min(rates) > 1.5, f"L^2 rate too low: {rates}"


def test_h1_convergence_constant_a():
    """H^1 semi-norm convergence rate should be ~ 1.0 (Cea's lemma)."""
    a = lambda x: 1.0
    f = lambda x: np.pi ** 2 * np.sin(np.pi * x)
    du_ex = lambda x: np.pi * np.cos(np.pi * x)

    Ns   = [20, 40, 80, 160]
    errs = []
    for N in Ns:
        xn, uh, _, _ = solve_fem(a, f, N=N)
        duh = np.gradient(uh, xn)
        err = np.sqrt(np.trapezoid((duh - du_ex(xn)) ** 2, xn))
        errs.append(err)

    rates = [np.log2(errs[i - 1] / errs[i]) for i in range(1, len(errs))]
    print(f"PASSED  h1_convergence_constant_a  "
          f"rates = {[round(r, 2) for r in rates]}  (expected ~1.0)")
    assert min(rates) > 0.75, f"H^1 rate too low: {rates}"


def test_l2_convergence_variable_a():
    """Variable-coefficient a(x) = 1 + 0.5 sin(pi x). L^2 rate ~ 2.0."""
    a = lambda x: 1.0 + 0.5 * np.sin(np.pi * x)
    f = lambda x: 1.0

    # Fine reference solution
    xr, ur, _, _ = solve_fem(a, f, N=1000)

    Ns   = [25, 50, 100, 200]
    errs = []
    for N in Ns:
        xn, uh, _, _ = solve_fem(a, f, N=N)
        ur_interp = np.interp(xn, xr, ur)
        err = np.sqrt(np.trapezoid((uh - ur_interp) ** 2, xn))
        errs.append(err)

    rates = [np.log2(errs[i - 1] / errs[i]) for i in range(1, len(errs))]
    print(f"PASSED  l2_convergence_variable_a  "
          f"rates = {[round(r, 2) for r in rates]}  (expected ~2.0)")
    assert min(rates) > 1.5, f"L^2 rate too low for variable a: {rates}"


def test_energy_balance():
    """
    Galerkin orthogonality: u_h^T K u_h = u_h^T F.
    This verifies the assembled system is self-consistent.
    """
    from mcmc_sampler import make_a_func
    theta = np.array([1.5, 0.8, 2.0, 1.2])
    a = make_a_func(theta)
    f = lambda x: np.pi ** 2 * np.sin(np.pi * x)
    _, u, K, F = solve_fem(a, f, N=100)
    u_int = u[1:-1]
    lhs   = u_int @ (K @ u_int)
    rhs   = u_int @ F
    err   = abs(lhs - rhs) / abs(rhs)
    assert err < 1e-10, f"Energy balance residual: {err:.2e}"
    print(f"PASSED  energy_balance  (residual = {err:.2e})")


# ------------------------------------------------------------------ #

if __name__ == '__main__':
    print()
    print("=" * 55)
    print("  FEM Convergence Tests")
    print("=" * 55)
    test_boundary_conditions()
    test_stiffness_matrix_spd()
    test_l2_convergence_constant_a()
    test_h1_convergence_constant_a()
    test_l2_convergence_variable_a()
    test_energy_balance()
    print()
    print("=" * 55)
    print("  ALL 6 FEM TESTS PASSED")
    print("=" * 55)
