"""The formalism itself: normalisations, Levi-Civita connection, Eqs. (3)-(10)."""
import numpy as np
import pytest
import sympy as sp

from ecgravity.algebra import DIM, det, ee_wedge, eeee, inverse, scalar_from_two_form, so4_wedge
from ecgravity.geometry import (
    covariant_derivative_ee,
    covariant_derivative_so4,
    curvature,
    metric,
    ricci_scalar_metric,
    spin_connection_lc,
    torsion,
)
from ecgravity.paper import ec_density, eh_density, theta


def random_two_form(rng):
    F = rng.standard_normal((DIM,) * 4)
    F = F - F.transpose(1, 0, 2, 3)
    return F - F.transpose(0, 1, 3, 2)


def test_epsilon_contractions(rng):
    """eps e e R = 2 R det(e) and eps e e e e = 24 det(e) for any tetrad and curvature."""
    for _ in range(5):
        e = np.eye(DIM) + 0.4 * rng.standard_normal((DIM, DIM))
        F = random_two_form(rng)
        assert np.isclose(ee_wedge(e, F), 2 * scalar_from_two_form(F, e) * det(e))
        assert np.isclose(eeee(e), 24 * det(e))


@pytest.mark.parametrize("bg", ["flat", "curved"])
def test_lc_connection_is_torsion_free(bg, request, x):
    """Eqs. (4), (8): the tetrad-postulate connection has T^I = 0."""
    e, phi = request.getfixturevalue(bg)
    from ecgravity.paper import rescale

    e1 = rescale(e, phi)
    T = torsion(e1, spin_connection_lc(e1, x), x)
    assert all(t == 0 for t in T.flat)


def test_lc_connection_preserves_eps_ee(curved, x):
    """D_LC(eps_IJKL e^I ^ e^J) = 0, so int eps e e ^ D K is a boundary term."""
    e, _ = curved
    D = covariant_derivative_ee(e, spin_connection_lc(e, x), x)
    assert all(d == 0 for d in D.flat)


def test_einstein_cartan_on_shell_is_einstein_hilbert(curved, x):
    """Eq. (10) -> Eq. (1): S_EC[e, omega_LC(e)] = S_EH[g(e)] pointwise."""
    e, _ = curved
    R = curvature(spin_connection_lc(e, x), x)
    assert sp.simplify(ec_density(e, R) - eh_density(e, x)) == 0


def test_cartan_and_metric_ricci_scalars_agree(curved, x):
    e, _ = curved
    R = curvature(spin_connection_lc(e, x), x)
    assert sp.simplify(scalar_from_two_form(R, e) - ricci_scalar_metric(metric(e), x)) == 0


def test_curvature_shift_identity(curved, x):
    """Eq. (19): R[omega + theta] - R[omega] = D_omega theta + theta ^ theta."""
    e, phi = curved
    w = spin_connection_lc(e, x)
    th = theta(e, phi, x)
    lhs = curvature(w + th, x, simplify=False) - curvature(w, x, simplify=False)
    rhs = covariant_derivative_so4(w, th, x) + so4_wedge(th, th)
    assert all(sp.simplify(d) == 0 for d in (lhs - rhs).flat)


def test_inverse_tetrad(curved):
    e, _ = curved
    E = inverse(e)
    for m in range(DIM):
        for n in range(DIM):
            assert sp.simplify(sum(E[m, I] * e[I, n] for I in range(DIM))) == (1 if m == n else 0)
