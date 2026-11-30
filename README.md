# vcrit — critical volume fraction of a two-phase material (A + B)

A and B are loaded **in parallel** (iso-strain), perfectly bonded, both linear
elastic to brittle fracture. Area fraction = volume fraction, V = A_w / A_k.

![Reference case](docs/reference_case.png)

## Usage

```bash
pip install -r requirements.txt
python vcrit.py --RA 400 --EA 40 --RB 300 --EB 10 --VA 0.2 --save
python -m pytest -q
```

Units: `--RA/--RB` in MPa, `--EA/--EB` in GPa. `--VA` (default 0.2) is the volume
fraction of A. `--save` writes `vcrit_all.png` (all three plots) plus one PNG per
plot (`vcrit_constituents.png`, `vcrit_stress_strain.png`, `vcrit_strength_vs_VA.png`).
`--prefix` changes the file names and `--no-show` stops the plot window from opening.

## Equations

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

## Edge cases

- **R_mw ≤ R_ms** (or E_w ≤ E_s): V_crit ≥ 1, so adding w can never make the
  material stronger than s alone. It can still make it stiffer.
- **ε_A* = ε_B\***: both phases break together, and the strength is the rule of
  mixtures V_A·R_mA + (1 − V_A)·R_mB. V_min and V_crit are not defined.
- All inputs must be > 0 and 0 ≤ V_A ≤ 1.

## Reference case

E_A = 40 GPa, R_mA = 400 MPa, E_B = 10 GPa, R_mB = 300 MPa gives ε_A* = 1 %,
ε_B* = 3 %, A breaks first, σ_s = 100 MPa, V_min = 1/3 and V_crit = 2/3.
At V_A = 0.2: E1 = 16 GPa, R_mc = 160 MPa, the stress drops to 80 MPa,
E2 = 8 GPa, and final failure is at 240 MPa (ε = 3 %). The material is spoiled.
