#!/usr/bin/env python3
"""CLI: failure check of a single unidirectional ply (thin plate, plane stress)
with the Maximum-stress and Tsai-Wu criteria, optional thermal stress.

Examples:
    python plycheck.py --material T300/5208 --t 0.5 --sx 400 --sy 20 --txy 30
    python plycheck.py --material T300/5208 --t 0.5 --Nx 200 --Ny 10 --Nxy 15 \\
        --dT -150 --constrained --save
    python plycheck.py --micromech --Vf 0.6 --Ef1 230 --Ef2 15 --Gf12 15 --nuf 0.2 \\
        --af1 -0.5 --af2 10 --Rf 3500 --Em 3.5 --num 0.35 --am 55 --Rm 70 \\
        --Xc 1200 --Yt 40 --Yc 200 --S 70 --sx 500
"""
from __future__ import annotations

import argparse

import numpy as np

from compmech.failure import check_all
from compmech.materials import LIBRARY, get_material, load_json
from compmech.micromech import Fibre, Matrix, ply_from_constituents
from compmech.ply import (analyse_ply, compliance, stiffness, Qbar,
                          stresses_from_running_loads)
from compmech.style import FORMATS

PROPS = ("E1", "E2", "G12", "nu12", "Xt", "Xc", "Yt", "Yc", "S", "a1", "a2")


def build_parser():
    ap = argparse.ArgumentParser(description="UD ply failure check (plane stress): "
                                             "Max stress + Tsai-Wu.")
    g = ap.add_argument_group("material (library, JSON file, or micromechanics)")
    g.add_argument("--material", help=f"library name: {', '.join(LIBRARY)}")
    g.add_argument("--json", help="JSON file with ply properties (a1/a2 in 1e-6/K)")
    g.add_argument("--list-materials", action="store_true", help="print the library and exit")
    for p, h in (("E1", "GPa"), ("E2", "GPa"), ("G12", "GPa"), ("nu12", "-"), ("Xt", "MPa"),
                 ("Xc", "MPa, magnitude"), ("Yt", "MPa"), ("Yc", "MPa, magnitude"),
                 ("S", "MPa"), ("a1", "1e-6/K"), ("a2", "1e-6/K")):
        g.add_argument(f"--{p}", type=float, help=f"override/custom {p} ({h})")

    mm = ap.add_argument_group("micromechanics (fibre + matrix -> ply)")
    mm.add_argument("--micromech", action="store_true", help="derive E1,E2,G12,nu12,a1,a2 (and Xt)")
    mm.add_argument("--Vf", type=float, help="fibre volume fraction")
    for p, h in (("Ef1", "GPa"), ("Ef2", "GPa, default Ef1"), ("Gf12", "GPa"), ("nuf", "-"),
                 ("af1", "1e-6/K"), ("af2", "1e-6/K, default af1"), ("Rf", "MPa"),
                 ("Em", "GPa"), ("num", "-"), ("am", "1e-6/K"), ("Rm", "MPa")):
        mm.add_argument(f"--{p}", type=float, help=h)

    ld = ap.add_argument_group("loads (stresses in MPa, or running loads in N/mm)")
    for p in ("sx", "sy", "txy"):
        ld.add_argument(f"--{p}", type=float, help=f"{p} (MPa)")
    for p in ("Nx", "Ny", "Nxy"):
        ld.add_argument(f"--{p}", type=float, help=f"{p} (N/mm), sigma = N/t")
    ld.add_argument("--t", type=float, default=0.5, help="ply/plate thickness in mm (default 0.5)")
    ld.add_argument("--theta", type=float, default=0.0, help="ply angle in degrees (default 0)")
    ld.add_argument("--dT", type=float, default=0.0, help="temperature change from stress-free state (K)")
    ld.add_argument("--constrained", action="store_true",
                    help="ply restrained in its plane (thermal stress = -Q a dT); default free")
    ld.add_argument("--f12", type=float, default=-0.5, help="Tsai-Wu F12* (default -0.5)")

    out = ap.add_argument_group("output")
    out.add_argument("--save", action="store_true", help="write figure files")
    out.add_argument("--prefix", default="ply", help="file name prefix")
    out.add_argument("--format", default="png", choices=FORMATS)
    out.add_argument("--no-show", action="store_true", help="do not open a plot window")
    return ap


def resolve_material(a):
    over = {p: getattr(a, p) for p in PROPS}
    for k in ("a1", "a2"):
        if over[k] is not None:
            over[k] *= 1e-6
    if a.micromech:
        need = ("Vf", "Ef1", "nuf", "af1", "Em", "num", "am", "Xc", "Yt", "Yc", "S")
        miss = [n for n in need if getattr(a, n) is None]
        if miss:
            raise ValueError("micromechanics needs: " + ", ".join("--" + n for n in miss))
        f = Fibre(a.Ef1, a.nuf, a.af1 * 1e-6, a.Rf, a.Ef2, a.Gf12,
                  None if a.af2 is None else a.af2 * 1e-6)
        m = Matrix(a.Em, a.num, a.am * 1e-6, a.Rm)
        return ply_from_constituents(f, m, a.Vf, Xc=a.Xc, Yt=a.Yt, Yc=a.Yc, S=a.S, Xt=a.Xt)
    if a.json:
        base = load_json(a.json)
    elif a.material:
        base = get_material(a.material)
    else:
        miss = [p for p in PROPS[:9] if over[p] is None]
        if miss:
            raise ValueError("give --material, --json, --micromech, or all of: "
                             + ", ".join("--" + p for p in miss))
        from compmech.materials import PlyMaterial
        return PlyMaterial("custom", **{p: (over[p] if over[p] is not None else 0.0)
                                        for p in PROPS}).validate()
    return base.with_overrides(**over)


def resolve_loads(a):
    s = [a.sx, a.sy, a.txy]
    n = [a.Nx, a.Ny, a.Nxy]
    if any(v is not None for v in s) and any(v is not None for v in n):
        raise ValueError("give stresses (--sx/--sy/--txy) or running loads (--Nx/--Ny/--Nxy), not both")
    if any(v is not None for v in n):
        return stresses_from_running_loads(*[v or 0.0 for v in n], a.t), True
    return np.array([v or 0.0 for v in s], dtype=float), False


def _vec(v, fmt="{:9.4g}"):
    return "  ".join(fmt.format(x) for x in v)


def _mat(M):
    return "\n".join("    [" + "  ".join(f"{x:9.4g}" for x in row) + " ]" for row in M)


def report(st, results, from_N: bool) -> str:
    m = st.material
    L = [f"=== UD ply: {m.name}  ({m.source}) ===",
         f"E1 = {m.E1:.4g} GPa, E2 = {m.E2:.4g} GPa, G12 = {m.G12:.4g} GPa, "
         f"nu12 = {m.nu12:.3g}, nu21 = {m.nu21:.4g}",
         f"Xt = {m.Xt:.4g}, Xc = {m.Xc:.4g}, Yt = {m.Yt:.4g}, Yc = {m.Yc:.4g}, S = {m.S:.4g} MPa",
         f"a1 = {m.a1 * 1e6:.3g}e-6/K, a2 = {m.a2 * 1e6:.3g}e-6/K",
         f"Thin plate t = {st.t:g} mm, plane stress (sigma3 = tau13 = tau23 = 0), "
         f"ply angle theta = {st.theta:g} deg",
         "", "Q (GPa):", _mat(stiffness(m))]
    if st.theta:
        L += ["Qbar (GPa) at theta:", _mat(Qbar(m, st.theta))]
    L += ["S (1/TPa):", _mat(compliance(m) * 1000), ""]
    src = " (from N/t)" if from_N else ""
    L += [f"Applied  {{sx, sy, txy}}{src}  = {_vec(st.s_xy)} MPa",
          f"Material {{s1, s2, t12}} mech   = {_vec(st.s12_mech)} MPa",
          f"Strains  {{e1, e2, g12}} mech   = {_vec(st.e12_mech * 100)} %"]
    if st.dT:
        L.append(f"Free thermal strain {{a1, a2}}dT = {_vec(st.e12_free_th[:2] * 100)} %  "
                 f"(dT = {st.dT:g} K)")
        if st.constrained:
            L.append(f"Thermal stress (constrained)  = {_vec(st.s12_th)} MPa")
            L.append(f"Total {{s1, s2, t12}}           = {_vec(st.s12_total)} MPa")
        else:
            L.append("Free ply: thermal expansion is unrestrained -> no thermal stress.")
    L += ["", f"{'criterion':<11}{'FI':>9}{'SF':>9}   governing mode"]
    for r in results:
        verdict = "FAILS" if r.SF < 1 else "safe"
        L.append(f"{r.name:<11}{r.FI:>9.3f}{r.SF:>9.3f}   {r.mode}  -> {verdict}")
    ms = results[0]
    L.append("Max-stress ratios: " + ", ".join(f"{k} {v:.3f}" for k, v in ms.ratios.items()))
    L.append("(FI = criterion value at the applied load, >= 1 fails; SF = factor on the "
             "mechanical load to reach failure, thermal stress held fixed)")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.list_materials:
        for m in LIBRARY.values():
            print(f"{m.name:<16} E1={m.E1:g} E2={m.E2:g} G12={m.G12:g} nu12={m.nu12:g} "
                  f"Xt={m.Xt:g} Xc={m.Xc:g} Yt={m.Yt:g} Yc={m.Yc:g} S={m.S:g} "
                  f"a1={m.a1 * 1e6:g}e-6 a2={m.a2 * 1e6:g}e-6  [{m.source}]")
        return 0
    try:
        mat = resolve_material(a)
        s_xy, from_N = resolve_loads(a)
        st = analyse_ply(mat, s_xy, theta=a.theta, t=a.t, dT=a.dT, constrained=a.constrained)
        results = check_all(mat, st.s12_mech, st.s12_th, a.f12)
    except ValueError as e:
        ap.error(str(e))
    print(report(st, results, from_N))

    if a.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from compmech.plots_ply import make_ply_figures

    _, saved = make_ply_figures(st, results, a.f12, save=a.save, prefix=a.prefix, fmt=a.format)
    for p in saved:
        print(f"saved {p}")
    if not a.no_show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
