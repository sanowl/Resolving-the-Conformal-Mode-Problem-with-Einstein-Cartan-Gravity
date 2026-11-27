"""Index conventions and the small amount of exterior algebra the paper needs.

Conventions (chosen to match arXiv:2611.33278):

* Euclidean signature, internal metric ``delta_IJ``; internal indices are raised
  and lowered freely, so ``w^I_J = w^{IJ}``.
* tetrad            ``e[I, mu]``          = e^I_mu
* inverse tetrad    ``E[mu, I]``          = e_I^mu
* so(4) 1-form      ``w[I, J, mu]``       = w^{IJ}_mu, antisymmetric in I, J
* so(4) 2-form      ``F[I, J, mu, nu]``   = F^{IJ}_{mu nu}, with F^{IJ} = 1/2 F^{IJ}_{mu nu} dx^mu ^ dx^nu
* a 4-form is represented by its coefficient of dx^0 ^ dx^1 ^ dx^2 ^ dx^3.

Every function accepts float arrays (fast ``einsum`` path) or numpy object arrays
that hold sympy expressions (explicit loops over the 24 permutations).
"""
from __future__ import annotations

from itertools import permutations

import numpy as np
import sympy as sp

DIM = 4


def _sign(p) -> int:
    p, s = list(p), 1
    for i in range(len(p)):
        while p[i] != i:
            j = p[i]
            p[i], p[j] = p[j], p[i]
            s = -s
    return s


PERMS = [(p, _sign(p)) for p in permutations(range(DIM))]
EPS = np.zeros((DIM,) * 4, dtype=int)
for _p, _s in PERMS:
    EPS[_p] = _s


def is_symbolic(*arrays) -> bool:
    return any(np.asarray(a).dtype == object for a in arrays)


def zeros(shape, symbolic: bool):
    if symbolic:
        out = np.empty(shape, dtype=object)
        out.fill(sp.Integer(0))
        return out
    return np.zeros(shape)


def simplify_array(arr):
    out = np.empty(arr.shape, dtype=object)
    for idx in np.ndindex(arr.shape):
        out[idx] = sp.simplify(arr[idx])
    return out


def inverse(e):
    """Inverse tetrad E[mu, I] with sum_I E[mu, I] e[I, nu] = delta."""
    if not is_symbolic(e):
        return np.linalg.inv(e)
    M = sp.Matrix(DIM, DIM, lambda i, j: e[i, j])
    Minv = M.inv()
    out = np.empty((DIM, DIM), dtype=object)
    for i in range(DIM):
        for j in range(DIM):
            out[i, j] = sp.simplify(Minv[i, j])
    return out


def det(e):
    if not is_symbolic(e):
        return np.linalg.det(e)
    return sp.simplify(sp.Matrix(DIM, DIM, lambda i, j: e[i, j]).det())


def ee_wedge(e, F):
    """eps_IJKL e^I ^ e^J ^ F^KL  (4-form coefficient)."""
    e, F = np.asarray(e), np.asarray(F)
    if not is_symbolic(e, F):
        return 0.5 * np.einsum("mnrs,IJKL,Im,Jn,KLrs->", EPS, EPS, e, e, F)
    total = sp.Integer(0)
    for (m, n, r, s), s1 in PERMS:
        for (I, J, K, L), s2 in PERMS:
            total += s1 * s2 * e[I, m] * e[J, n] * F[K, L, r, s]
    return total / 2


def eeee(e):
    """eps_IJKL e^I ^ e^J ^ e^K ^ e^L  (= 24 det e)."""
    e = np.asarray(e)
    if not is_symbolic(e):
        return np.einsum("mnrs,IJKL,Im,Jn,Kr,Ls->", EPS, EPS, e, e, e, e)
    total = sp.Integer(0)
    for (m, n, r, s), s1 in PERMS:
        for (I, J, K, L), s2 in PERMS:
            total += s1 * s2 * e[I, m] * e[J, n] * e[K, r] * e[L, s]
    return total


def so4_wedge(A, B):
    """(A ^ B)^{KL} = A^K_M ^ B^{ML} for so(4)-valued 1-forms, as 2-form components."""
    A, B = np.asarray(A), np.asarray(B)
    if not is_symbolic(A, B):
        C = np.einsum("KMa,MLb->KLab", A, B)
        return C - C.transpose(0, 1, 3, 2)
    C = zeros((DIM,) * 4, True)
    for K, L, a, b in np.ndindex(C.shape):
        C[K, L, a, b] = sum(A[K, M, a] * B[M, L, b] - A[K, M, b] * B[M, L, a] for M in range(DIM))
    return C


def ee_two_form(e):
    """B_KL = eps_IJKL e^I ^ e^J as 2-form components B[K, L, mu, nu]."""
    e = np.asarray(e)
    if not is_symbolic(e):
        ee = np.einsum("Im,Jn->IJmn", e, e)
        return np.einsum("IJKL,IJmn->KLmn", EPS, ee - ee.transpose(0, 1, 3, 2))
    B = zeros((DIM,) * 4, True)
    for K, L, m, n in np.ndindex(B.shape):
        B[K, L, m, n] = sum(
            EPS[I, J, K, L] * (e[I, m] * e[J, n] - e[I, n] * e[J, m])
            for I in range(DIM) for J in range(DIM) if EPS[I, J, K, L]
        )
    return B


def scalar_from_two_form(F, e):
    """R = e^mu_M e^nu_N R^{MN}_{mu nu} (the paper's R[omega], below Eq. 14)."""
    E = inverse(e)
    if not is_symbolic(F, e):
        return np.einsum("mK,nL,KLmn->", E, E, F)
    return sum(E[m, K] * E[n, L] * F[K, L, m, n] for K, L, m, n in np.ndindex((DIM,) * 4))
