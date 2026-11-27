import numpy as np
import pytest
import sympy as sp

from ecgravity.algebra import DIM, zeros

X = sp.symbols("x0:4", real=True)


def diag_tetrad(entries):
    e = zeros((DIM, DIM), True)
    for i, v in enumerate(entries):
        e[i, i] = v
    return e


@pytest.fixture(scope="session")
def x():
    return X


@pytest.fixture(scope="session")
def flat():
    """Flat tetrad and a fully general conformal factor phi(x0..x3)."""
    return diag_tetrad([sp.Integer(1)] * 4), sp.Function("phi")(*X)


@pytest.fixture(scope="session")
def curved():
    """A generic diagonal (curved) tetrad depending on x0, x1, and phi(x0, x1)."""
    A, B, C, D = (sp.Function(n, positive=True)(X[0], X[1]) for n in "ABCD")
    return diag_tetrad([A, B, C, D]), sp.Function("phi")(X[0], X[1])


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(2611)
