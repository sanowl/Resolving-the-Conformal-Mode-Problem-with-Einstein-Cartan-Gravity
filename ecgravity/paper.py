"""The constructions of arXiv:2611.33278, equation by equation.

Alexander, Isichei & Magueijo, "Resolving the Conformal Mode Problem with
Einstein-Cartan Gravity" (2026).  Equation numbers refer to that paper.
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from .algebra import DIM, EPS, det, ee_wedge, eeee, inverse, is_symbolic, so4_wedge, zeros
from .geometry import metric, ricci_scalar_metric

G, LAMBDA = sp.symbols("G Lambda", positive=True)


# --------------------------------------------------------------------- actions
def ec_density(e, R, Lam=LAMBDA, G=G):
    """Integrand of the Euclidean Einstein-Cartan action, Eq. (7):

        -1/(32 pi G) eps_IJKL e^I ^ e^J ^ [R^KL - Lambda/6 e^K ^ e^L]
    """
    symbolic = is_symbolic(e, R) or isinstance(Lam, sp.Basic) or isinstance(G, sp.Basic)
    pi = sp.pi if symbolic else np.pi
    return -(ee_wedge(e, R) - Lam / 6 * eeee(e)) / (32 * pi * G)


def eh_density(e, x, Lam=LAMBDA, G=G):
    """Integrand of the Euclidean Einstein-Hilbert action, Eq. (1), sqrt(g) = det e."""
    return -det(e) * (ricci_scalar_metric(metric(e), x) - 2 * Lam) / (16 * sp.pi * G)


def rescale(e, phi):
    """Conformal rescaling of the tetrad at fixed connection, Eq. (11): e -> e^phi e."""
    out = np.empty(np.shape(e), dtype=object)
    for idx in np.ndindex(out.shape):
        out[idx] = sp.exp(phi) * e[idx]
    return out


def theta(e, phi, x):
    """theta^{IJ} = e^I grad^J phi - e^J grad^I phi, Eq. (16).

    grad^J phi = e^mu_J d_mu phi is the frame derivative of the *original* tetrad.
    Claimed: omega_LC(e^phi e) = omega_LC(e) + theta.
    """
    E = inverse(e)
    grad = [sum(E[nu, J] * sp.diff(phi, x[nu]) for nu in range(DIM)) for J in range(DIM)]
    th = zeros((DIM, DIM, DIM), True)
    for I, J, mu in np.ndindex(th.shape):
        th[I, J, mu] = e[I, mu] * grad[J] - e[J, mu] * grad[I]
    return th


# ------------------------------------------------------- conformal saddle, Eqs. 12-14, 29-30
def conformal_saddle(normalisation: str = "correct"):
    """Extremise the fixed-connection action (12) over y = e^{2 phi}, pointwise.

    Per unit coordinate volume the integrand of (12) is

        -1/(32 pi G) [ y * (eps e e R) - y^2 * Lambda/6 * (eps e e e e) ].

    With ``normalisation="correct"`` the contractions are eps e e R = 2 R sqrt(g) and
    eps e e e e = 24 sqrt(g) (checked numerically in the tests).  With
    ``normalisation="paper"`` they are replaced by R and 1, which is what reproduces
    the paper's Eq. (13), y_min = 3R/Lambda.

    Returns (y_min, S_min) with S_min the on-shell density per sqrt(g) d^4x.
    """
    y, R = sp.symbols("y R", positive=True)
    A, C = {"correct": (2 * R, 24), "paper": (R, 1)}[normalisation]
    S = -(A * y - LAMBDA / 6 * C * y**2) / (32 * sp.pi * G)
    y_min = sp.solve(sp.diff(S, y), y)[0]
    return sp.simplify(y_min), sp.simplify(S.subs(y, y_min))


# ------------------------------------------------------------ contorsion sector
def contorsion_basis():
    """24 independent unit contorsions K^{KL}_N (antisymmetric in K, L), at e = identity."""
    basis = []
    for K in range(DIM):
        for L in range(K + 1, DIM):
            for N in range(DIM):
                b = np.zeros((DIM,) * 3)
                b[K, L, N], b[L, K, N] = 1.0, -1.0
                basis.append(b)
    return basis


def irreducible_parts(K):
    """Split a contorsion K_{KLN} into its trace-vector, axial and tensor pieces."""
    v = np.einsum("NLN->L", K)
    I4 = np.eye(DIM)
    vec = (np.einsum("KN,L->KLN", I4, v) - np.einsum("LN,K->KLN", I4, v)) / 3
    axial = (K + K.transpose(1, 2, 0) + K.transpose(2, 0, 1)) / 3
    return vec, axial, K - vec - axial


def contorsion_action(K, G=1.0):
    """Q[K] = -1/(32 pi G) eps_IJKL e^I ^ e^J ^ K^K_M ^ K^{ML} at e = identity.

    For a torsion-free reference connection,
        S_EC[e, omega_LC(e) + K] = S_EH[e] + int Q[K]   (up to a boundary term),
    because D_LC(eps e e) = 0.  Q contains no derivatives: it is ultralocal.
    """
    return -ee_wedge(np.eye(DIM), so4_wedge(K, K)) / (32 * np.pi * G)


def contorsion_hessian(G=1.0):
    """Matrix M with Q[sum_a k_a b_a] = k^T M k over the 24-dim contorsion basis."""
    basis = contorsion_basis()
    q = [contorsion_action(b, G) for b in basis]
    n = len(basis)
    M = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            M[i, j] = 0.5 * (contorsion_action(basis[i] + basis[j], G) - q[i] - q[j])
    return M


def norm2(K):
    """|K|^2 over independent components (each unordered K,L pair counted once)."""
    return 0.5 * float(np.sum(K**2))


def ricci_scalar_of_constant_connection(K):
    """R[omega] for a constant connection omega = K on e = identity (so d omega = 0)."""
    return ee_wedge(np.eye(DIM), so4_wedge(K, K)) / 2


# ---------------------------------------------------------- the paper's Eq. 24 bracket
def eq24_bracket(a):
    """The three-term bracket of Eq. (24) per unit volume, for grad phi = a (e = identity)."""
    t1 = 24 * a @ a
    t2 = np.einsum("IJKL,IJKM,M,L->", EPS, EPS, a, a)
    t3 = np.einsum("IJKL,IJML,K,M->", EPS, EPS, a, a)
    return t1 - t2 - t3


def theta_constant(a):
    """theta^{IJ}_mu = delta^I_mu a^J - delta^J_mu a^I for constant grad phi = a."""
    I4 = np.eye(DIM)
    return np.einsum("Im,J->IJm", I4, a) - np.einsum("Jm,I->IJm", I4, a)
