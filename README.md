# Composite-Mechanics

Small Python tools for composite materials coursework:

1. **`vcrit.py`**: critical volume fraction of a two-phase material A + B
   (parallel / iso-strain), optionally with **thermal residual stress** from a CTE mismatch.
2. **`plycheck.py`**: failure check of a **single unidirectional ply** in a thin-walled
   plate (plane stress) with the **Maximum stress** and **Tsai-Wu** criteria,
   optionally with thermal stress.

```bash
pip install -r requirements.txt
python -m pytest -q
```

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
| `--aA --aB` | coefficients of thermal expansion (10⁻⁶/K, default 0) |
| `--dT` | temperature change from the stress-free (cure) state, K; cool-down is negative |
| `--save --prefix --format png\|svg\|pdf --no-show` | output files |

### Equations (ΔT = 0)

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

Plot 3 shades the strength **lost** (red) or **gained** (green) relative to the
matrix alone, and marks the *spoils* / *improves* ranges along the x-axis.

### Thermal residual stress (ΔT ≠ 0)

After cooling from the cure temperature, the phases want to shrink by different
amounts (α_A·ΔT vs α_B·ΔT). Because they are bonded (same strain) and there is no
external load (equilibrium), each phase is left with a residual stress:

| | |
|---|---|
| Common thermal strain | ᾱ = (V_A E_A α_A + V_B E_B α_B) / (V_A E_A + V_B E_B) |
| Residual stress | σ_i,res = E_i (ᾱ − α_i) ΔT,  with V_A σ_A,res + V_B σ_B,res = 0 |
| Effective failure strain | ε_i,eff = ε_i* − (ᾱ − α_i) ΔT  (mechanical strain at which i breaks) |
| First failure | σ_k1 = E1 · ε_w,eff (the residual parts cancel in the total) |

The phase in residual tension (usually the matrix after cool-down) breaks
earlier; the one in compression breaks later. Which phase breaks first can
swap. Since ᾱ depends on V, V_min and V_crit are solved numerically; with
ΔT = 0 they equal the closed form above. The tool warns if a phase already
cracks from the residual stress alone.

![Thermal case](docs/thermal_case.png)

Example (carbon fibre / epoxy, cooled 100 K):

```bash
python vcrit.py --RA 3500 --EA 230 --RB 70 --EB 3 --aA -0.5 --aB 55 --dT -100 --VA 0.6
```
→ residual stress σ_A = −11 MPa (fibre in compression), σ_B = +16.5 MPa (matrix in
tension, about 24 % of its strength before any load). V_crit moves from 0.70 % to 0.22 %.

### Edge cases

- **R_mw ≤ R_ms** (or E_w ≤ E_s): V_crit ≥ 1, so adding w can never make the
  material stronger than s alone. It can still make it stiffer.
- **ε_A,eff = ε_B,eff**: both phases break together; with ΔT = 0 the strength is the rule of
  mixtures V_A·R_mA + (1 − V_A)·R_mB. V_min and V_crit are not defined.
- All strengths and moduli must be > 0 and 0 ≤ V_A ≤ 1.

### Reference case

E_A = 40 GPa, R_mA = 400 MPa, E_B = 10 GPa, R_mB = 300 MPa gives ε_A* = 1 %,
ε_B* = 3 %, A breaks first, σ_s = 100 MPa, V_min = 1/3 and V_crit = 2/3.
At V_A = 0.2: E1 = 16 GPa, R_mc = 160 MPa, the stress drops to 80 MPa,
E2 = 8 GPa, and final failure is at 240 MPa (ε = 3 %). The material is spoiled.

---

## 2. Unidirectional ply in a thin plate: `plycheck.py`

A single UD ply of thickness t (e.g. 0.5 mm) is thin, so **plane stress** applies:
σ₃ = τ₁₃ = τ₂₃ = 0, and the ply is described by 4 elastic constants
**E₁, E₂, G₁₂, ν₁₂** plus the strengths Xt, Xc, Yt, Yc, S and the CTEs α₁, α₂.
Loads are the in-plane σx, σy, τxy (MPa) or running loads Nx, Ny, Nxy (N/mm),
with σ = N / t.

![Ply case](docs/ply_case.png)

```bash
python plycheck.py --material T300/5208 --t 0.5 --Nx 300 --Ny 5 --Nxy 10 --save
python plycheck.py --material T300/5208 --t 0.5 --Nx 300 --Ny 5 --Nxy 10 --dT -150 --constrained
python plycheck.py --list-materials
```

| flag | meaning |
|---|---|
| `--material NAME` | library ply: T300/5208, AS4/3501-6, E-glass/epoxy, Kevlar49/epoxy |
| `--json FILE` | your own ply (keys as in `PlyMaterial`; a1/a2 in 10⁻⁶/K) |
| `--E1 --E2 --G12 --nu12 --Xt --Xc --Yt --Yc --S --a1 --a2` | override single values, or give all of them for a custom ply |
| `--micromech --Vf --Ef1 [--Ef2 --Gf12] --nuf --af1 [--af2] --Rf --Em --num --am --Rm` | derive the ply from fibre + matrix (strengths Xc, Yt, Yc, S still required) |
| `--sx --sy --txy` or `--Nx --Ny --Nxy` | loads (MPa) or running loads (N/mm) |
| `--t` | thickness in mm (default 0.5) |
| `--theta` | ply angle in degrees (default 0); the fibre direction is rotated from x |
| `--dT`, `--constrained` | temperature change; free ply (default) or restrained in its plane |
| `--f12` | Tsai-Wu interaction coefficient F₁₂* (default −0.5) |

Library values are typical textbook data (Tsai & Hahn; Daniel & Ishai). Check them
against your course data.

### Ply mechanics

| | |
|---|---|
| Reduced stiffness | Q₁₁ = E₁/(1−ν₁₂ν₂₁), Q₂₂ = E₂/(1−ν₁₂ν₂₁), Q₁₂ = ν₁₂E₂/(1−ν₁₂ν₂₁), Q₆₆ = G₁₂;  ν₂₁ = ν₁₂E₂/E₁ |
| Rotation x-y → 1-2 | {σ₁, σ₂, τ₁₂} = T(θ) {σx, σy, τxy},  T = [[c², s², 2cs], [s², c², −2cs], [−cs, cs, c²−s²]] |
| Thin plate | σ = N / t |
| Thermal, free ply | free strains α₁ΔT, α₂ΔT, **no stress** |
| Thermal, constrained ply | σ_th = −Q {α₁, α₂, 0} ΔT (e.g. ply bonded to a rigid frame) |

### Failure criteria

The thermal stress is a fixed part of the state; the **safety factor SF** scales
only the mechanical load: σ = σ_th + SF · σ_mech reaches failure. **FI** is the
criterion value at the applied load (≥ 1 → fails).

- **Maximum stress**: σ₁/Xt (or |σ₁|/Xc), σ₂/Yt (or |σ₂|/Yc), |τ₁₂|/S, each checked
  separately. The largest ratio gives the mode: fibre tension or compression,
  matrix tension or compression, or in-plane shear.
- **Tsai-Wu**: F₁σ₁ + F₂σ₂ + F₁₁σ₁² + F₂₂σ₂² + F₆₆τ₁₂² + 2F₁₂σ₁σ₂ = 1, with
  F₁ = 1/Xt − 1/Xc, F₂ = 1/Yt − 1/Yc, F₁₁ = 1/(XtXc), F₂₂ = 1/(YtYc), F₆₆ = 1/S²,
  F₁₂ = F₁₂*·√(F₁₁F₂₂). SF is the positive root of a·SF² + b·SF + c = 0.

The plots show the Tsai-Wu ellipse and the Max-stress rectangle in the σ₁–σ₂ and
σ₂–τ₁₂ planes (sliced at the failure point), the load path from the thermal state
through the applied load to failure, and the safety factor versus ply angle for
the same loads.

### Example: why thermal stress matters

The same 0.5 mm T300/5208 ply with Nx = 300, Ny = 5, Nxy = 10 N/mm, cooled by 150 K:

| | σ₂ total | Max stress SF | Tsai-Wu SF |
|---|---|---|---|
| free ply | 10 MPa | 2.50 (fibre tension) | 1.72 |
| constrained ply | 44.9 MPa | 0.51 (matrix tension) | 0.56 |

Restraining the cool-down puts the matrix in about 35 MPa of transverse tension
(Yt = 40 MPa) before any load is applied, so the ply now cracks along the fibres.

### Micromechanics

| | |
|---|---|
| E₁, ν₁₂ | rule of mixtures |
| E₂, G₁₂ | Halpin-Tsai, ξ = 2 and ξ = 1 |
| α₁ | (E_f1 α_f1 V_f + E_m α_m V_m) / E₁ |
| α₂ | (1+ν_f) α_f2 V_f + (1+ν_m) α_m V_m − α₁ ν₁₂ (Schapery) |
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
