"""Statements in arXiv:2611.33278 that do not survive the computation.

Each test asserts the *correct* result and documents what the paper says instead.
"""
import numpy as np
import pytest
import sympy as sp
from sympy.calculus.euler import euler_equations

from ecgravity.algebra import DIM, det, ee_wedge, scalar_from_two_form, so4_wedge
from ecgravity.geometry import covariant_derivative_so4, metric, ricci_scalar_metric, spin_connection_lc
from ecgravity.paper import (
    G,
    LAMBDA,
    conformal_saddle,
    contorsion_action,
    contorsion_hessian,
    eq24_bracket,
    irreducible_parts,
    norm2,
    rescale,
    theta,
    theta_constant,
)

R = sp.Symbol("R", positive=True)


def test_eq13_saddle_misnormalised():
    """Paper Eq. (13): y_min = 3R/Lambda.  Correct: R/(4 Lambda), a factor 12 smaller.

    3R/Lambda is exactly what you get by replacing eps e e R^KL -> R and
    eps e e e e -> 1, i.e. by dropping the epsilon contractions (2 and 24).
    """
    y_paper, _ = conformal_saddle("paper")
    y_true, _ = conformal_saddle("correct")
    assert sp.simplify(y_paper - 3 * R / LAMBDA) == 0
    assert sp.simplify(y_paper / y_true) == 12
    # de Sitter (R = 4 Lambda) solves the field equations, so its saddle must be y = 1
    assert y_true.subs(R, 4 * LAMBDA) == 1
    assert y_paper.subs(R, 4 * LAMBDA) == 12


def test_eq14_on_shell_action_misnormalised():
    """Paper Eq. (14) = -3/(64 pi G Lambda) eps e e R^KL * R  =  -3 R^2 sqrt(g)/(32 pi G Lambda).
    The correct value is Eq. (30), -R^2 sqrt(g)/(128 pi G Lambda): Eqs. (13)/(14) and (29)/(30)
    are the same function, so the 'factors of 4/3 and 3/2' the paper reports are artefacts."""
    eq14 = -3 / (64 * sp.pi * G * LAMBDA) * (2 * R) * R
    _, eq30 = conformal_saddle("correct")
    assert sp.simplify(eq14 / eq30) == 12
    # at R = 4 Lambda only Eq. (30) reproduces the de Sitter density -Lambda/(8 pi G)
    assert sp.simplify(eq14.subs(R, 4 * LAMBDA) + LAMBDA / (8 * sp.pi * G)) != 0


def test_eq23_D_theta_is_not_a_boundary_term(flat, x):
    """Paper, below Eq. (23): 'D_omega theta is a boundary term'.  With the e^{2phi} weight it is not."""
    e, phi = flat
    th = theta(e, phi, x)
    dens = sp.exp(2 * phi) * ee_wedge(e, covariant_derivative_so4(spin_connection_lc(e, x), th, x))
    EL = sp.simplify(sp.expand(euler_equations(dens, [phi], phi.args)[0].lhs.rewrite(sp.exp)))
    assert EL != 0


def test_eq24_theta_wedge_theta_has_the_wrong_sign(rng):
    """Paper Eq. (24) says the theta^theta term alone gives +12 (grad phi)^2 per volume.
    Direct evaluation gives -12: theta^theta alone has the *opposite* sign to Eq. (25).
    Eq. (25) is still right, because the D theta term (not a boundary term) contributes -12/16piG,
    twice as much with the opposite sign: -12 + 6 = -6."""
    a = rng.standard_normal(DIM)
    th = theta_constant(a)
    assert eq24_bracket(a) == pytest.approx(12 * a @ a)
    assert ee_wedge(np.eye(DIM), so4_wedge(th, th)) == pytest.approx(-12 * a @ a)


def test_eq30_metric_R2_is_not_locally_weyl_invariant(flat, x):
    """Paper below Eq. (30): sqrt(g) R^2 is conformally invariant 'due to R -> e^{-2phi} R'.
    In metric form R picks up -6 box(phi) - 6 (grad phi)^2; only constant rescalings are a symmetry.
    (The first-order Eq. (14), with omega held fixed, *is* locally Weyl invariant.)"""
    e, phi = flat
    e1 = rescale(e, phi)
    dens = det(e1) * ricci_scalar_metric(metric(e1), x) ** 2  # original density is 0 (flat)
    a, t = sp.symbols("a t", positive=True)
    val = sp.integrate(dens.subs(phi, a * sp.sin(x[0])).doit().subs(x[0], t), (t, 0, 2 * sp.pi))
    assert sp.simplify(val - 9 * sp.pi * a**2 * (3 * a**2 + 4)) == 0


def test_contorsion_sector_is_indefinite():
    """Beyond the paper: S_EC[e, omega_LC + K] = S_EH[e] + Q[K] with Q ultralocal and

        Q = 1/(16 pi G) (2 |K_vector|^2 + 2 |K_axial|^2 - |K_tensor|^2).

    The 16 tensor directions are negative: the Euclidean EC action is unbounded below at fixed
    tetrad, pointwise, for any Lambda."""
    ev = np.linalg.eigvalsh(contorsion_hessian(G=1.0)) * 16 * np.pi
    vals, counts = np.unique(np.round(ev, 9), return_counts=True)
    assert list(vals) == [-1.0, 2.0] and list(counts) == [16, 8]

    K = np.random.default_rng(0).standard_normal((DIM,) * 3)
    K = K - K.transpose(1, 0, 2)
    v, ax, t = irreducible_parts(K)
    expected = (2 * norm2(v) + 2 * norm2(ax) - norm2(t)) / (16 * np.pi)
    assert contorsion_action(K) == pytest.approx(expected)


def test_tensor_torsion_raises_curvature_scalar():
    """For omega = lambda K_tensor, R[omega] grows like +lambda^2, so the paper's endpoint
    S_min = -R^2/(128 pi G Lambda) -> -infinity like -lambda^4."""
    from ecgravity.experiments import r2_endpoint_scan

    lams = np.array([1.0, 2.0, 4.0, 8.0])
    S, Rw = r2_endpoint_scan(lams)
    assert np.all(Rw > 0) and np.allclose(Rw / lams**2, Rw[0])
    assert np.allclose(S / lams**4, S[0]) and S[0] < 0
