# Composite-Mechanics

Small Python tools for composite materials coursework:

1. **`vcrit.py`**: critical volume fraction of a two-phase material A + B
   (parallel / iso-strain).
2. **`plycheck.py`**: failure check of a **single unidirectional ply** in a thin-walled
   plate (plane stress) with the **Maximum stress** and **Tsai-Wu** criteria.

```bash
pip install -r requirements.txt
python -m pytest -q
```

All figures are black and grey only: series are told apart by line style,
marker shape and direct labels, so they also print cleanly.

---

## 1. Two-phase material A + B: `vcrit.py`

A and B are loaded **in parallel** (iso-strain), perfectly bonded, both linear
elastic to brittle fracture. Area fraction = volume fraction, V = A_w / A_k.

![Reference case](docs/reference_case.png)

```bash
python vcrit.py --RA 400 --EA 40 --RB 300 --EB 10 --VA 0.2 --save
```

| flag | meaning |
|---|---|
| `--RA --RB` | ultimate strengths (MPa) |
| `--EA --EB` | Young's moduli (GPa) |
| `--VA` | volume fraction of A (default 0.2) |
| `--save --prefix --format png\|svg\|pdf --no-show` | output files |

In the plots, A is a solid line with circles and B a dashed line with squares.

### Equations

Notation: k = composite, w = the phase that breaks first, s = the other phase.

| | |
|---|---|
| Failure strains | ε_A* = R_mA / E_A,  ε_B* = R_mB / E_B |
| First-failing phase w | the phase with the smaller ε*. V_w = V_A if A breaks first, else 1 − V_A |
| Stress in s when w breaks | σ_s = E_s · ε_w*  (not R_ms) |
| 1. Both phases intact (= R_mc) | σ_k1 = R_mw · V_w + σ_s · (1 − V_w) |
| 2. Only s carries the load | σ_k2 = R_ms · (1 − V_w) |
| 3. Strength | R_mk = max(σ_k1, σ_k2) |
| 4. Minimum fraction | V_min = (R_ms − σ_s) / (R_mw + R_ms − σ_s) |
| 5. Critical fraction | V_crit = (R_ms − σ_s) / (R_mw − σ_s) |
| 6. Verdict | V_w < V_crit → w **spoils** the material; V_w > V_crit → it **improves** it |

Stress–strain curve at a given V_A: E1 = V_A·E_A + (1 − V_A)·E_B up to R_mc at ε_w*.
If σ_k2 > R_mc, the stress then drops to V_s·E_s·ε_w* and rises with slope
E2 = V_s·E_s up to V_s·R_ms at ε_s*. Otherwise the material fails at R_mc.

The strength plot hatches the strength **lost** relative to the matrix alone and
marks the *spoils* / *improves* sides of V_crit.

### Edge cases

- **R_mw ≤ R_ms** (or E_w ≤ E_s): V_crit ≥ 1, so adding w can never make the
  material stronger than s alone. It can still make it stiffer.
- **ε_A* = ε_B\***: both phases break together, and the strength is the rule of
  mixtures V_A·R_mA + (1 − V_A)·R_mB. V_min and V_crit are not defined.
- All inputs must be > 0 and 0 ≤ V_A ≤ 1.

### Reference case

E_A = 40 GPa, R_mA = 400 MPa, E_B = 10 GPa, R_mB = 300 MPa gives ε_A* = 1 %,
ε_B* = 3 %, A breaks first, σ_s = 100 MPa, V_min = 1/3 and V_crit = 2/3.
At V_A = 0.2: E1 = 16 GPa, R_mc = 160 MPa, the stress drops to 80 MPa,
E2 = 8 GPa, and final failure is at 240 MPa (ε = 3 %). The material is spoiled.

---

## 2. Unidirectional ply in a thin plate: `plycheck.py`

A single UD ply of thickness t (e.g. 0.5 mm) is thin, so **plane stress** applies:
σ₃ = τ₁₃ = τ₂₃ = 0, and the ply is described by 4 elastic constants
**E₁, E₂, G₁₂, ν₁₂** plus the strengths Xt, Xc, Yt, Yc, S.
Loads are the in-plane σx, σy, τxy (MPa) or running loads Nx, Ny, Nxy (N/mm),
with σ = N / t.

![Ply case](docs/ply_case.png)

```bash
python plycheck.py --material T300/5208 --t 0.5 --Nx 300 --Ny 5 --Nxy 10 --save
python plycheck.py --material T300/5208 --t 0.5 --sx 400 --sy 60 --txy 30
python plycheck.py --list-materials
```

| flag | meaning |
|---|---|
| `--material NAME` | library ply: T300/5208, AS4/3501-6, E-glass/epoxy, Kevlar49/epoxy |
| `--json FILE` | your own ply (keys as in `PlyMaterial`) |
| `--E1 --E2 --G12 --nu12 --Xt --Xc --Yt --Yc --S` | override single values, or give all of them for a custom ply |
| `--micromech --Vf --Ef1 [--Ef2 --Gf12] --nuf --Rf --Em --num --Rm` | derive the ply from fibre + matrix (strengths Xc, Yt, Yc, S still required) |
| `--sx --sy --txy` or `--Nx --Ny --Nxy` | loads (MPa) or running loads (N/mm) |
| `--t` | thickness in mm (default 0.5) |
| `--theta` | ply angle in degrees (default 0); the fibre direction is rotated from x |
| `--f12` | Tsai-Wu interaction coefficient F₁₂* (default −0.5) |

Library values are typical textbook data (Tsai & Hahn; Daniel & Ishai). Check them
against your course data.

### Ply mechanics

| | |
|---|---|
| Reduced stiffness | Q₁₁ = E₁/(1−ν₁₂ν₂₁), Q₂₂ = E₂/(1−ν₁₂ν₂₁), Q₁₂ = ν₁₂E₂/(1−ν₁₂ν₂₁), Q₆₆ = G₁₂;  ν₂₁ = ν₁₂E₂/E₁ |
| Rotation x-y → 1-2 | {σ₁, σ₂, τ₁₂} = T(θ) {σx, σy, τxy},  T = [[c², s², 2cs], [s², c², −2cs], [−cs, cs, c²−s²]] |
| Thin plate | σ = N / t |

### Failure criteria

**FI** is the criterion value at the applied load (≥ 1 → fails); the **safety
factor SF** is the factor by which the whole applied load can be scaled until
failure (SF < 1 → fails).

- **Maximum stress**: σ₁/Xt (or |σ₁|/Xc), σ₂/Yt (or |σ₂|/Yc), |τ₁₂|/S, each checked
  separately. The largest ratio gives the mode: fibre tension or compression,
  matrix tension or compression, or in-plane shear. SF = 1 / FI.
- **Tsai-Wu**: F₁σ₁ + F₂σ₂ + F₁₁σ₁² + F₂₂σ₂² + F₆₆τ₁₂² + 2F₁₂σ₁σ₂ = 1, with
  F₁ = 1/Xt − 1/Xc, F₂ = 1/Yt − 1/Yc, F₁₁ = 1/(XtXc), F₂₂ = 1/(YtYc), F₆₆ = 1/S²,
  F₁₂ = F₁₂*·√(F₁₁F₂₂). SF is the positive root of a·SF² + b·SF − 1 = 0
  (a = quadratic part, b = linear part of the criterion at the applied stress).

### Reading the envelope plots (normalised stresses)

The fibre strength (~1500 MPa) is 10–40 times the transverse strengths, so in MPa
the envelope is a thin sliver. The plots therefore use stresses **divided by the
strength in that direction**:

    σ₁/X  with X = Xt (σ₁ ≥ 0) or Xc (σ₁ < 0)
    σ₂/Y  with Y = Yt (σ₂ ≥ 0) or Yc (σ₂ < 0)
    τ₁₂/S

- The **Max-stress** envelope is the square from −1 to 1 (dashed grey); the
  strength values in MPa are written at ±1 on the top and right axes.
- The **Tsai-Wu** envelope (solid black, grey inside) passes through (±1, 0) and
  (0, ±1). It has a visible kink where an axis crosses zero, because tension and
  compression are divided by different strengths (for T300, Yt = 40 MPa but
  Yc = 246 MPa). That is the price of reading every direction on the same scale.
- Each panel is a **slice** of the 3-D envelope: σ₁–σ₂ at the τ₁₂ of the Tsai-Wu
  failure point, σ₂–τ₁₂ at its σ₁ (shown top-right of each panel), so the Tsai-Wu
  failure point ✕ lies on the drawn curve.
- The applied load is the open circle; a proportional load path is the dotted
  straight line from the origin through it to the failure points (✕ Tsai-Wu,
  ◆ Max stress). The axes widen automatically when the load is outside the envelope.

### Micromechanics

| | |
|---|---|
| E₁, ν₁₂ | rule of mixtures |
| E₂, G₁₂ | Halpin-Tsai, ξ = 2 and ξ = 1 |
| Xt | two-phase iso-strain model of section 1 (fibre = A, matrix = B) |

---

## Layout

```
compmech/   twophase.py, plots_twophase.py, materials.py, micromech.py,
            ply.py, failure.py, plots_ply.py, style.py
vcrit.py    two-phase CLI
plycheck.py ply CLI
tests/      pytest suite
```

Planned next: ply at ±45° and laminates (classical lamination theory).
