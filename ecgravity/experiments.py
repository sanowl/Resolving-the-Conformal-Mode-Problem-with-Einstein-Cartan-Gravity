"""Numerical experiments: along which directions is the Euclidean action bounded below?

Units: 16 pi G = 1 and Lambda = 1 unless stated.  All actions are per unit
coordinate 4-volume, on a flat reference tetrad e = identity (a periodic box).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import sympy as sp
from scipy.integrate import quad

from .algebra import DIM, zeros
from .geometry import curvature, spin_connection_lc
from .paper import (
    contorsion_action,
    ec_density,
    eh_density,
    irreducible_parts,
    norm2,
    rescale,
    ricci_scalar_of_constant_connection,
)

G_UNIT = 1 / (16 * np.pi)


@lru_cache(maxsize=1)
def _wiggle_densities():
    """Symbolic densities for e' = e^phi * identity with phi = a sin(k x0).

    Built with the general Cartan machinery (no hand-derived formulas).
    """
    x = sp.symbols("x0:4", real=True)
    k, a, Lam, G = sp.symbols("k a Lambda G", positive=True)
    phi = a * sp.sin(k * x[0])

    e0 = zeros((DIM, DIM), True)
    for i in range(DIM):
        e0[i, i] = sp.Integer(1)
    e1 = rescale(e0, phi)

    R_lc = curvature(spin_connection_lc(e1, x), x)  # omega follows the rescaled tetrad
    R_fixed = zeros((DIM,) * 4, True)                 # omega held at omega_LC(identity) = 0

    exprs = {
        "Einstein-Hilbert, g -> e^(2 phi) g": eh_density(e1, x, Lam, G),
        "Einstein-Cartan, omega = omega_LC(e^phi e)": ec_density(e1, R_lc, Lam, G),
        "Einstein-Cartan, omega held fixed (paper)": ec_density(e1, R_fixed, Lam, G),
    }
    return {name: sp.lambdify((x[0], k, a, Lam, G), sp.simplify(ex), "numpy") for name, ex in exprs.items()}


def conformal_wiggle_scan(ks, amplitude=0.4, Lam=1.0, G=G_UNIT):
    """Average action density for a conformal wiggle phi = amplitude * sin(k x0)."""
    out = {}
    for name, f in _wiggle_densities().items():
        vals = []
        for k in ks:
            period = 2 * np.pi / k
            val, _ = quad(lambda t: f(t, k, amplitude, Lam, G), 0, period, limit=200)
            vals.append(val / period)
        out[name] = np.array(vals)
    return out


def unit_irreducible_contorsions(seed=0):
    """A random contorsion split into vector / axial / tensor parts, each with |K| = 1."""
    K = np.random.default_rng(seed).standard_normal((DIM,) * 3)
    K = K - K.transpose(1, 0, 2)
    parts = irreducible_parts(K)
    return {name: p / np.sqrt(norm2(p)) for name, p in zip(("vector", "axial", "tensor"), parts)}


def torsion_scan(lams, Lam=1.0, G=G_UNIT, seed=0):
    """S_EC at fixed tetrad e = identity with omega = lambda * K (constant contorsion)."""
    lam_term = ec_density(np.eye(DIM), np.zeros((DIM,) * 4), Lam, G)
    return {name: np.array([contorsion_action(l * K, G) + lam_term for l in lams])
            for name, K in unit_irreducible_contorsions(seed).items()}


def r2_endpoint_scan(lams, Lam=1.0, G=G_UNIT, seed=0):
    """The paper's conformally-minimised action (Eqs. 14/30, correct normalisation),

        S_min[omega] = -R[omega]^2 / (128 pi G Lambda)   if R[omega] > 0, else 0 (y -> 0),

    evaluated for omega = lambda * K_tensor on e = identity.
    """
    K = unit_irreducible_contorsions(seed)["tensor"]
    R = np.array([ricci_scalar_of_constant_connection(l * K) for l in lams])
    return np.where(R > 0, -R**2 / (128 * np.pi * G * Lam), 0.0), R
