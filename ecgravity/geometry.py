"""Symbolic Cartan geometry: metric, Levi-Civita spin connection, curvature, torsion.

All functions take numpy object arrays of sympy expressions (see ``algebra`` for
index conventions) and a tuple of coordinate symbols ``x``.
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from .algebra import DIM, inverse, simplify_array, zeros


def metric(e):
    """g_{mu nu} = delta_IJ e^I_mu e^J_nu."""
    return sp.Matrix(DIM, DIM, lambda m, n: sp.simplify(sum(e[I, m] * e[I, n] for I in range(DIM))))


def christoffel(g, x):
    """Gam[l, m, n] = Gamma^l_{m n} of the metric g."""
    ginv = sp.simplify(g.inv())
    Gam = zeros((DIM,) * 3, True)
    for l, m, n in np.ndindex(Gam.shape):
        Gam[l, m, n] = sp.simplify(sum(
            ginv[l, s] * (sp.diff(g[s, m], x[n]) + sp.diff(g[s, n], x[m]) - sp.diff(g[m, n], x[s]))
            for s in range(DIM)) / 2)
    return Gam


def spin_connection_lc(e, x):
    """Torsion-free spin connection from the tetrad postulate (paper, above Eq. 3):

        d_nu e^I_mu + w^I_J nu e^J_mu = Gamma^l_{nu mu} e^I_l
    """
    E = inverse(e)
    Gam = christoffel(metric(e), x)
    w = zeros((DIM, DIM, DIM), True)
    for I, J, nu in np.ndindex(w.shape):
        w[I, J, nu] = sp.simplify(sum(
            (sum(Gam[l, nu, mu] * e[I, l] for l in range(DIM)) - sp.diff(e[I, mu], x[nu])) * E[mu, J]
            for mu in range(DIM)))
    return w


def curvature(w, x, simplify=True):
    """R^{IJ} = d w^{IJ} + w^I_K ^ w^{KJ}  (Eq. 5)."""
    R = zeros((DIM,) * 4, True)
    for I, J, m, n in np.ndindex(R.shape):
        R[I, J, m, n] = (sp.diff(w[I, J, n], x[m]) - sp.diff(w[I, J, m], x[n])
                         + sum(w[I, K, m] * w[K, J, n] - w[I, K, n] * w[K, J, m] for K in range(DIM)))
    return simplify_array(R) if simplify else R


def torsion(e, w, x):
    """T^I = d e^I + w^I_J ^ e^J  (Eq. 3), components T[I, mu, nu]."""
    T = zeros((DIM,) * 3, True)
    for I, m, n in np.ndindex(T.shape):
        T[I, m, n] = sp.simplify(
            sp.diff(e[I, n], x[m]) - sp.diff(e[I, m], x[n])
            + sum(w[I, J, m] * e[J, n] - w[I, J, n] * e[J, m] for J in range(DIM)))
    return T


def covariant_derivative_so4(w, A, x):
    """D_w A^{IJ} = dA^{IJ} + w^I_K ^ A^{KJ} + w^J_K ^ A^{IK} for an so(4)-valued 1-form A."""
    D = zeros((DIM,) * 4, True)
    for I, J, m, n in np.ndindex(D.shape):
        D[I, J, m, n] = (sp.diff(A[I, J, n], x[m]) - sp.diff(A[I, J, m], x[n])
                         + sum(w[I, K, m] * A[K, J, n] - w[I, K, n] * A[K, J, m]
                               + w[J, K, m] * A[I, K, n] - w[J, K, n] * A[I, K, m] for K in range(DIM)))
    return D


def covariant_derivative_ee(e, w, x):
    """D_w (eps_IJKL e^I ^ e^J), a 3-form with components [K, L, m, n, r].

    It vanishes for the Levi-Civita connection; that is what makes
    int eps e e ^ D K a boundary term in the split S_EC = S_EH + Q[K].
    """
    from .algebra import ee_two_form

    B = ee_two_form(e)

    def cyc(f, m, n, r):
        return f(m, n, r) + f(n, r, m) + f(r, m, n)

    D = zeros((DIM,) * 5, True)
    for K, L, m, n, r in np.ndindex(D.shape):
        D[K, L, m, n, r] = sp.simplify(cyc(
            lambda a, b, c: sp.diff(B[K, L, b, c], x[a])
            + sum(w[K, M, a] * B[M, L, b, c] + w[L, M, a] * B[K, M, b, c] for M in range(DIM)),
            m, n, r))
    return D


def ricci_scalar_metric(g, x):
    """Ricci scalar computed the metric way, as an independent cross-check."""
    ginv = sp.simplify(g.inv())
    Gam = christoffel(g, x)
    total = sp.Integer(0)
    for m in range(DIM):
        for n in range(DIM):
            if ginv[m, n] == 0:
                continue
            Ric = sum(sp.diff(Gam[l, m, n], x[l]) - sp.diff(Gam[l, m, l], x[n])
                      + sum(Gam[l, l, s] * Gam[s, m, n] - Gam[l, n, s] * Gam[s, m, l] for s in range(DIM))
                      for l in range(DIM))
            total += ginv[m, n] * Ric
    return sp.simplify(total)
