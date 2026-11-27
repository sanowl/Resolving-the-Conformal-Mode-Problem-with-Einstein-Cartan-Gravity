"""Equations of arXiv:2611.33278 that check out."""
import numpy as np
import pytest
import sympy as sp
from sympy.calculus.euler import euler_equations

from ecgravity.algebra import DIM, det, ee_wedge, inverse, scalar_from_two_form, so4_wedge, zeros
from ecgravity.geometry import covariant_derivative_so4, curvature, metric, ricci_scalar_metric, spin_connection_lc
from ecgravity.paper import G, LAMBDA, conformal_saddle, ec_density, rescale, theta


def is_total_derivative(density, phi, x):
    """A density is a boundary term iff its Euler-Lagrange expression vanishes identically."""
    EL = euler_equations(density, [phi], phi.args)[0].lhs
    return sp.simplify(sp.expand(EL.rewrite(sp.exp))) == 0


def grad2(e, phi, x):
    E = inverse(e)
    return sum((sum(E[m, I] * sp.diff(phi, x[m]) for m in range(DIM))) ** 2 for I in range(DIM))


@pytest.mark.parametrize("bg", ["flat", "curved"])
def test_eq2_conformal_kinetic_term(bg, request, x):
    """Eq. (2): sqrt(g')R' = sqrt(g) e^{2phi}(R + 6 (grad phi)^2) + total derivative.

    In S = -1/(16 pi G) int sqrt(g)(R - 2 Lambda) this is the wrong-sign kinetic term.
    """
    e, phi = request.getfixturevalue(bg)
    e1 = rescale(e, phi)
    lhs = det(e1) * ricci_scalar_metric(metric(e1), x)
    rhs = det(e) * sp.exp(2 * phi) * (ricci_scalar_metric(metric(e), x) + 6 * grad2(e, phi, x))
    assert is_total_derivative(lhs - rhs, phi, x)


@pytest.mark.parametrize("bg", ["flat", "curved"])
def test_eq16_levi_civita_shift(bg, request, x):
    """Eq. (16): omega_LC(e^phi e) = omega_LC(e) + theta."""
    e, phi = request.getfixturevalue(bg)
    diff = spin_connection_lc(rescale(e, phi), x) - spin_connection_lc(e, x) - theta(e, phi, x)
    assert all(sp.simplify(d) == 0 for d in diff.flat)


def test_eq12_no_conformal_derivatives_at_fixed_connection(curved, x):
    """Eq. (12): with omega held fixed, S_EC[e^phi e, omega] contains no derivative of phi."""
    e, phi = curved
    R = curvature(spin_connection_lc(e, x), x)  # any fixed connection
    dens = ec_density(rescale(e, phi), R)
    assert not dens.has(sp.Derivative(phi, x[0])) and not dens.has(sp.Derivative(phi, x[1]))
    y = sp.Symbol("y", positive=True)
    S_y = sp.simplify(dens.subs(sp.exp(phi), sp.sqrt(y)))
    assert sp.degree(sp.expand(S_y), y) == 2  # -A y + B y^2 / 6


def test_eq25_eq26_full_shift_vs_contorsion(flat, x):
    """Eqs. (25), (26): the total Levi-Civita curvature shift gives -6/(16piG) e^{2phi}(grad phi)^2
    (up to a boundary term), and the contorsion K' = -theta gives exactly +6/(16piG) of the same."""
    e, phi = flat
    th = theta(e, phi, x)
    w = spin_connection_lc(e, x)
    shift = covariant_derivative_so4(w, th, x) + so4_wedge(th, th)
    kin = sp.exp(2 * phi) * grad2(e, phi, x) / (16 * sp.pi * G)

    Q_theta = -sp.exp(2 * phi) * ee_wedge(e, shift) / (32 * sp.pi * G)
    assert is_total_derivative(Q_theta - (-6 * kin), phi, x)

    Kp = -th
    Q_K = -sp.exp(2 * phi) * ee_wedge(e, so4_wedge(Kp, Kp)) / (32 * sp.pi * G)
    assert sp.simplify(Q_K - 6 * kin) == 0


def test_eq28_on_shell_fixed_connection_action(curved, x):
    """Eq. (28): (12) at omega = omega_LC(e) is EH of e^{2phi}g without the kinetic term."""
    e, phi = curved
    R = curvature(spin_connection_lc(e, x), x)
    dens = ec_density(rescale(e, phi), R)
    Rg = ricci_scalar_metric(metric(e), x)
    expected = -det(e) * (sp.exp(2 * phi) * Rg - 2 * LAMBDA * sp.exp(4 * phi)) / (16 * sp.pi * G)
    assert sp.simplify(dens - expected) == 0


def test_eq29_eq30_saddle():
    """Eqs. (29), (30): y_min = R/(4 Lambda) and S_min = -R^2/(128 pi G Lambda)."""
    R = sp.Symbol("R", positive=True)
    y_min, S_min = conformal_saddle("correct")
    assert sp.simplify(y_min - R / (4 * LAMBDA)) == 0
    assert sp.simplify(S_min + R**2 / (128 * sp.pi * G * LAMBDA)) == 0
    # the paper's own consistency check below Eq. (30): R = 4 Lambda gives -Lambda/(8 pi G)
    assert sp.simplify(S_min.subs(R, 4 * LAMBDA) + LAMBDA / (8 * sp.pi * G)) == 0


def test_eq32_de_sitter_is_its_own_conformal_saddle(rng):
    """R^KL = Lambda/3 e^K ^ e^L solves the tetrad equation (32); then R = 4 Lambda and the
    correctly normalised saddle is y_min = 1, i.e. no rescaling, as it must be."""
    Lam = 0.7
    e = np.eye(DIM) + 0.3 * rng.standard_normal((DIM, DIM))
    ee = np.einsum("Km,Ln->KLmn", e, e)
    R = Lam / 3 * (ee - ee.transpose(0, 1, 3, 2))
    assert np.isclose(scalar_from_two_form(R, e), 4 * Lam)
    y_min, _ = conformal_saddle("correct")
    assert float(y_min.subs({sp.Symbol("R", positive=True): 4 * Lam, LAMBDA: Lam})) == pytest.approx(1.0)
