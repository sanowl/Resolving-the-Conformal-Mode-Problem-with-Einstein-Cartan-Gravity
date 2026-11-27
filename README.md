# Resolving the Conformal Mode Problem with Einstein–Cartan Gravity: a reproduction

A computer-algebra reproduction and audit of

> S. Alexander, R. Isichei, J. Magueijo, *Resolving the Conformal Mode Problem with
> Einstein–Cartan Gravity*, [arXiv:2611.33278](https://arxiv.org/abs/2611.33278) [gr-qc] (Nov 2026).

The paper contains no algorithm or data, only derivations. So "implementing" it here means
redoing every equation symbolically with SymPy, and testing the paper's central
claim numerically.

## What the paper claims

The Euclidean Einstein–Hilbert action is unbounded below. Under the rescaling g → e^{2φ}g it picks up a
wrong-sign kinetic term −6 e^{2φ}(∇φ)²/(16πG), so rapid conformal wiggles drive S → −∞
(Gibbons–Hawking–Perry 1978). The paper works in first-order Einstein–Cartan gravity, where the tetrad *e* and
spin connection *ω* are independent. It observes that rescaling e → e^φ e **at fixed ω** produces no
kinetic term at all: the action becomes −Ay + By²/6 with y = e^{2φ}, which is bounded below for Λ > 0. The
bad term comes back only when ω is set to the Levi-Civita connection of the rescaled tetrad. The paper reads
this as a torsion shift K′ = K − θ cancelling the Levi-Civita shift. Eliminating φ at its saddle then gives an
R²/Λ action.

## Findings

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/action_scans_dark.png">
  <img alt="Three panels. (a) The Einstein–Hilbert action falls like −k² under conformal wiggles while the fixed-connection Einstein–Cartan action is flat. (b) At fixed tetrad, vector and axial torsion raise the action but tensor torsion lowers it without bound. (c) The paper's R²/Λ endpoint falls like −λ⁴." src="figures/action_scans_light.png">
</picture>

1. **The core observation is correct but built in** (panel a, blue). The first-order action contains no
   derivatives of *e*, so rescaling *e* at fixed *ω* cannot produce a kinetic term.
2. **The conformal factor problem is moved, not resolved.** Writing ω = ω_LC(e) + K gives exactly
   S_EC[e, ω] = S_EH[e] + ∫Q_e[K], because D_LC(ε e∧e) = 0 makes the D K term a boundary term (tested). Q is
   quadratic in K and has no derivatives. So the ω path integral is Gaussian and returns e^{−S_EH[e]}, wrong-sign
   conformal term included (panel a, orange: Einstein–Cartan with ω following the tetrad is identical to
   Einstein–Hilbert). The paper's last paragraph concedes that a "joint integration contour" is still needed.
3. **The first-order action has an instability of its own** (panel b). At fixed tetrad,
   Q = (2|K_vector|² + 2|K_axial|² − |K_tensor|²)/(16πG). The Euclidean Einstein–Cartan action is therefore
   unbounded below along the 16 tensor-torsion directions. This holds at every point, for any Λ, with no
   wiggles needed.
4. **The R²/Λ endpoint is unbounded below** (panel c). S_min = −R[ω]²/(128πGΛ) ≤ 0, and tensor torsion makes
   R[ω] grow like λ², so S_min falls like −λ⁴.
5. **Algebra errors** (see the table): Eqs. 13 and 14 are off by a factor of 12. The step from Eq. 23 to Eq. 24
   contains two errors that cancel. The claim below Eq. 30 that the metric-form √g R² is Weyl invariant is false.

## Equation-by-equation report

Output of `python scripts/reproduce.py`:

| Eq. | Paper says | Computed | Verdict |
|---|---|---|---|
| 1, 7, 10 | S_EC[e, ω_LC(e)] = S_EH[g] | pointwise identity on a generic curved tetrad | ✅ reproduced |
| 4, 8 | ω_LC is torsion-free; D(e∧e) = 0 | T = 0 and D_LC(ε e e) = 0 | ✅ reproduced |
| 2 | √g′R′ ≃ √g e^{2φ}(R + 6(∇φ)²): wrong-sign kinetic term | difference is a total derivative (flat and curved) | ✅ reproduced |
| 12 | fixed ω: no derivatives of φ, L = −Ay + By²/6 | no ∂φ appears | ✅ reproduced |
| 13 | y_min = 3R/Λ | y_min = R/(4Λ). 3R/Λ comes out only if the ε-contractions 2 and 24 are dropped | ❌ error |
| 14 | S = −3/(64πGΛ) ∫ ε e e R^{KL} R | S = −R²/(128πGΛ) √g. The paper's value is 12× too large | ❌ error |
| 29 | y_min = R/(4Λ) | y_min = R/(4Λ) | ✅ reproduced |
| 30 | S = −R²√g/(128πGΛ) | same; at R = 4Λ it gives −Λ/(8πG), the de Sitter value | ✅ reproduced |
| 13 vs 29 | "equivalent up to factors 4/3 and 3/2" | at ω = ω_LC they are the same function, so they agree exactly; the mismatch comes from the Eq. 13 slip | ❌ error |
| 16 | ω_LC(e^φ e) = ω_LC(e) + θ | curved tetrad, general φ | ✅ reproduced |
| 19 | R[ω+θ] − R[ω] = Dθ + θ∧θ | curved tetrad | ✅ reproduced |
| 23 | e^{2φ} ε e e Dθ is a boundary term | ε e e Dθ = −12□φ; with the e^{2φ} weight its Euler operator is not zero | ❌ error |
| 24 | θ∧θ alone gives +12(∇φ)² per volume | ε e e θ∧θ = −12(∇φ)² | ❌ error |
| 25 | Q_θ = −6/(16πG) ∫ √g e^{2φ}(∇φ)² | true only for Dθ + θ∧θ together: Dθ gives −12, θ∧θ gives +6 | ⚠️ result right, derivation wrong |
| 26 | Q_K = +6/(16πG) ∫ √g e^{2φ}(∇φ)² | exact, pointwise | ✅ reproduced |
| 28 | (12) at ω_LC(e) = EH without kinetic term | curved tetrad | ✅ reproduced |
| 30 (claim) | √g R² conformally invariant since R → e^{−2φ}R | metric R′ = e^{−2φ}(R − 6□φ − 6(∇φ)²), so only constant rescalings are a symmetry (the claim does hold for the first-order Eq. 14, with ω fixed) | ❌ error |
| 32 | e^J∧[R^{KL} − Λ/3 e^K∧e^L] = 0 | de Sitter solves it with R = 4Λ, so y_min must be 1: Eq. 29 gives 1, Eq. 13 gives 12. (ε_IJKL is missing in the printed equation) | ✅ reproduced |
| — | (not in the paper) torsion sector at fixed tetrad | Q eigenvalues ×16πG: −1 (16 directions), +2 (8 directions): unbounded below | ℹ️ new |

**The de Sitter check behind the Eq. 13 error:** de Sitter space solves the field equations, and the conformal
equation is one of them, so its conformal saddle must be y = 1 (no rescaling). R/(4Λ) at R = 4Λ gives 1.
The paper's 3R/Λ gives 12.

## Layout

```
ecgravity/
  algebra.py      ε-symbol, wedge products, 4-form contractions (numeric + symbolic)
  geometry.py     metric, Christoffels, Levi-Civita spin connection, curvature, torsion, D_ω
  paper.py        the paper's objects: EC/EH densities, rescaling (11), θ (16), saddle (13/29),
                  contorsion quadratic form and irreducible split
  experiments.py  numerical scans behind the figure
scripts/
  reproduce.py    the table above
  make_figure.py  figures/action_scans_{light,dark}.png
tests/            26 pytest checks: conventions, equations that hold, errata, experiments
```

## Running

```bash
pip install -e ".[test]"
pytest                       # ~30 s
python scripts/reproduce.py  # ~3 s
python scripts/make_figure.py
```

## Conventions and scope

- Euclidean signature, internal metric δ_IJ, R = dω + ω∧ω, and the tetrad postulate exactly as in the paper.
  Index layout is documented at the top of `ecgravity/algebra.py`.
- "X is a boundary term" is tested exactly: its Euler–Lagrange expression must vanish identically.
- The curved test background is a generic *diagonal* tetrad e = diag(A, B, C, D)(x⁰, x¹) with φ(x⁰, x¹). Flat-space
  checks use a fully general φ(x⁰, …, x³). Non-diagonal tetrads are covered only by the numeric ε-contraction
  checks.
- Finding 2 is an analytic argument: an exact split plus a Gaussian integral. The code verifies its ingredients
  (D_LC(ε e∧e) = 0, and Q is ultralocal and indefinite). It does not simulate a path integral.
