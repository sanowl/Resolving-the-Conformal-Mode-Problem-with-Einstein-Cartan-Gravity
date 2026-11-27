"""Equation-by-equation reproduction of arXiv:2611.33278.  Prints a markdown table.

    python scripts/reproduce.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

import numpy as np
import sympy as sp
from sympy.calculus.euler import euler_equations

from ecgravity.algebra import DIM, det, ee_wedge, inverse, scalar_from_two_form, so4_wedge, zeros
from ecgravity.geometry import (
    covariant_derivative_ee,
    covariant_derivative_so4,
    curvature,
    metric,
    ricci_scalar_metric,
    spin_connection_lc,
    torsion,
)
from ecgravity.paper import (
    G,
    LAMBDA,
    conformal_saddle,
    contorsion_hessian,
    ec_density,
    eh_density,
    eq24_bracket,
    rescale,
    theta,
    theta_constant,
)

OK, BAD, MIXED = "✅ reproduced", "❌ error", "⚠️ result right, derivation wrong"
x = sp.symbols("x0:4", real=True)
rows = []


def diag(entries):
    e = zeros((DIM, DIM), True)
    for i, v in enumerate(entries):
        e[i, i] = v
    return e


def fmt(expr):
    return (str(expr).replace("**2", "²").replace("Lambda", "Λ").replace("pi", "π").replace("*", ""))


def zero(expr):
    return sp.simplify(sp.expand(sp.sympify(expr).rewrite(sp.exp))) == 0


def boundary(dens, phi):
    return zero(euler_equations(dens, [phi], phi.args)[0].lhs)


def grad2(e, phi):
    E = inverse(e)
    return sum(sum(E[m, I] * sp.diff(phi, x[m]) for m in range(DIM)) ** 2 for I in range(DIM))


# backgrounds: a generic diagonal curved tetrad, and flat space with a fully general phi
A, B, C, D = (sp.Function(n, positive=True)(x[0], x[1]) for n in "ABCD")
ec, phic = diag([A, B, C, D]), sp.Function("phi")(x[0], x[1])
ef, phif = diag([sp.Integer(1)] * 4), sp.Function("phi")(*x)
w_c = spin_connection_lc(ec, x)
R_c = curvature(w_c, x)
Rsym = sp.Symbol("R", positive=True)

# ---- Eqs. 1, 7, 10
rows.append(("1, 7, 10", "S_EC[e, ω_LC(e)] = S_EH[g]",
             "pointwise identity on a generic curved tetrad",
             OK if zero(ec_density(ec, R_c) - eh_density(ec, x)) else BAD))

# ---- Eqs. 4, 8
ok = all(t == 0 for t in torsion(ec, w_c, x).flat) and all(d == 0 for d in covariant_derivative_ee(ec, w_c, x).flat)
rows.append(("4, 8", "ω_LC is torsion-free; D(e∧e) = 0", "T = 0 and D_LC(ε e e) = 0", OK if ok else BAD))

# ---- Eq. 2
for name, e, phi in (("flat", ef, phif), ("curved", ec, phic)):
    e1 = rescale(e, phi)
    lhs = det(e1) * ricci_scalar_metric(metric(e1), x)
    rhs = det(e) * sp.exp(2 * phi) * (ricci_scalar_metric(metric(e), x) + 6 * grad2(e, phi))
    rows.append(("2", "√g′R′ ≃ √g e^{2φ}(R + 6(∇φ)²): wrong-sign kinetic term",
                 f"difference is a total derivative ({name})", OK if boundary(lhs - rhs, phi) else BAD))

# ---- Eq. 12
dens12 = ec_density(rescale(ec, phic), R_c)
rows.append(("12", "fixed ω: no derivatives of φ, L = −Ay + By²/6",
             "no ∂φ appears", OK if all(not dens12.has(sp.Derivative(phic, xi)) for xi in x[:2]) else BAD))

# ---- Eqs. 13, 14, 29, 30
y_true, S_true = conformal_saddle("correct")
y_paper, _ = conformal_saddle("paper")
rows.append(("13", "y_min = 3R/Λ", f"y_min = {fmt(y_true)}  (3R/Λ only if the ε-contractions 2 and 24 are dropped)",
             OK if zero(y_true - 3 * Rsym / LAMBDA) else BAD))
eq14 = -3 / (64 * sp.pi * G * LAMBDA) * (2 * Rsym) * Rsym
rows.append(("14", "S = −3/(64πGΛ) ∫ ε e e R^{KL} R",
             f"S = {fmt(S_true)} √g  (paper's value is {sp.simplify(eq14 / S_true)}× too large)",
             OK if zero(eq14 - S_true) else BAD))
rows.append(("29", "y_min = R/(4Λ)", f"y_min = {fmt(y_true)}", OK if zero(y_true - Rsym / (4 * LAMBDA)) else BAD))
rows.append(("30", "S = −R²√g/(128πGΛ)",
             f"S = {fmt(S_true)} √g; at R = 4Λ: {fmt(sp.simplify(S_true.subs(Rsym, 4 * LAMBDA)))}, the dS value",
             OK if zero(S_true + Rsym**2 / (128 * sp.pi * G * LAMBDA)) else BAD))
rows.append(("13 vs 29", "'equivalent up to factors 4/3 and 3/2'",
             "they are the same function at ω = ω_LC, so equal exactly; mismatch is the Eq. 13 slip", BAD))

# ---- Eq. 16
d16 = spin_connection_lc(rescale(ec, phic), x) - w_c - theta(ec, phic, x)
rows.append(("16", "ω_LC(e^φ e) = ω_LC(e) + θ", "curved tetrad, general φ",
             OK if all(zero(v) for v in d16.flat) else BAD))

# ---- Eq. 19
th_c = theta(ec, phic, x)
d19 = (curvature(w_c + th_c, x, simplify=False) - curvature(w_c, x, simplify=False)
       - covariant_derivative_so4(w_c, th_c, x) - so4_wedge(th_c, th_c))
rows.append(("19", "R[ω+θ] − R[ω] = Dθ + θ∧θ", "curved tetrad", OK if all(zero(v) for v in d19.flat) else BAD))

# ---- Eqs. 23-26 (flat background, general phi)
th = theta(ef, phif, x)
eeD = ee_wedge(ef, covariant_derivative_so4(spin_connection_lc(ef, x), th, x))
eeTT = ee_wedge(ef, so4_wedge(th, th))
box = sum(sp.diff(phif, xi, 2) for xi in x)
kin = sp.exp(2 * phif) * grad2(ef, phif) / (16 * sp.pi * G)
D_is_boundary = boundary(sp.exp(2 * phif) * eeD, phif)
rows.append(("23", "e^{2φ} ε e e Dθ is a boundary term",
             f"ε e e Dθ = {sp.simplify(eeD / box)}□φ; with e^(2φ) weight its Euler operator ≠ 0",
             OK if D_is_boundary else BAD))
a = np.random.default_rng(0).standard_normal(DIM)
rows.append(("24", "θ∧θ alone gives +12(∇φ)² per volume",
             f"ε e e θ∧θ = {sp.simplify(eeTT / grad2(ef, phif))}(∇φ)²  (numeric: Eq.24 bracket "
             f"{eq24_bracket(a) / (a @ a):+.0f}, actual {ee_wedge(np.eye(4), so4_wedge(theta_constant(a), theta_constant(a))) / (a @ a):+.0f})",
             OK if zero(eeTT - 12 * grad2(ef, phif)) else BAD))
Q_theta = -sp.exp(2 * phif) * (eeD + eeTT) / (32 * sp.pi * G)
rows.append(("25", "Q_θ = −6/(16πG) ∫ √g e^{2φ}(∇φ)²",
             "true for Dθ + θ∧θ together: Dθ gives −12, θ∧θ gives +6",
             MIXED if boundary(Q_theta + 6 * kin, phif) else BAD))
Q_K = -sp.exp(2 * phif) * ee_wedge(ef, so4_wedge(-th, -th)) / (32 * sp.pi * G)
rows.append(("26", "Q_K = +6/(16πG) ∫ √g e^{2φ}(∇φ)²", "exact, pointwise", OK if zero(Q_K - 6 * kin) else BAD))

# ---- Eq. 28
exp28 = -det(ec) * (sp.exp(2 * phic) * ricci_scalar_metric(metric(ec), x)
                    - 2 * LAMBDA * sp.exp(4 * phic)) / (16 * sp.pi * G)
rows.append(("28", "(12) at ω_LC(e) = EH without kinetic term", "curved tetrad",
             OK if zero(dens12 - exp28) else BAD))

# ---- Eq. 30 invariance claim
e1 = rescale(ef, phif)
Rp = ricci_scalar_metric(metric(e1), x)
weyl_shift = zero(Rp * sp.exp(2 * phif) + 6 * box + 6 * grad2(ef, phif))
rows.append(("30 (claim)", "√g R² conformally invariant since R → e^{-2φ}R",
             "metric R′ = e^{−2φ}(R − 6□φ − 6(∇φ)²), so only constant rescalings are a symmetry "
             "(true in the first-order Eq. 14, with ω fixed)", BAD if weyl_shift else OK))

# ---- Eq. 32
Lam0 = 0.7
e0 = np.eye(DIM) + 0.3 * np.random.default_rng(1).standard_normal((DIM, DIM))
ee0 = np.einsum("Km,Ln->KLmn", e0, e0)
RdS = Lam0 / 3 * (ee0 - ee0.transpose(0, 1, 3, 2))
Rs = scalar_from_two_form(RdS, e0)
rows.append(("32", "e^J∧[R^{KL} − Λ/3 e^K∧e^L] = 0", f"dS solves it, R = {Rs / Lam0:.3f}Λ, so y_min must be 1: "
             f"Eq.29 gives {Rs / (4 * Lam0):.3f}, Eq.13 gives {3 * Rs / Lam0:.1f}  (ε_IJKL missing in print)", OK))

# ---- beyond the paper
ev = np.round(np.linalg.eigvalsh(contorsion_hessian(1.0)) * 16 * np.pi, 9)
vals, counts = np.unique(ev, return_counts=True)
rows.append(("—", "(not in paper) torsion sector at fixed tetrad",
             f"S = S_EH + Q[K], Q eigenvalues ×16πG: {dict(zip(vals.tolist(), counts.tolist()))} → "
             "unbounded below along 16 tensor directions", "ℹ️ new"))

print("| Eq. | Paper says | Computed | Verdict |")
print("|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
