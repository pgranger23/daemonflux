"""Order R, R2: a zero-solve proxy of the first-order term of stage 2 at n = 7
(preview; an estimate, not a measurement; ``stageB/STAGE2_DESIGN.md`` section 3).

Every node's coefficients shifted by an assumed mean offset ⟨δ⟩ = 1 km along the
horizontal projection of its line (away from the site, azimuth phi):
u + ⟨δ⟩ (sin phi ∂_E u + cos phi ∂_N u), the gradients by central differences on
the offset lattice of R1 (``stageB/b7``; L = 25 km).  The cells against the unmoved
ones give the response per km of mean offset; it is linear, so ⟨δ⟩ = 0.5 to 4 km
scales it.  Shown beside: the limit of G2.4(c1), 0.5%, and of G2.12/G2.13, 0.1%.
Writes ``stageB/preview_n07/R2_proxy_n07_preview.*``.

Usage::

    taskset -c 18 $PY tools/cascade3d/gates/preview_r2_proxy.py --n 7
"""

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402
import b_preview as P  # noqa: E402


def main(argv=None):
    import assemble_coef as AC
    import assemble_local as AL
    import lattice_offset as LO

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--delta-km", type=float, default=1.0)
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    ap.add_argument("--b7", default=os.path.join(BC.S, "stageB", "b7"))
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args(argv)
    md, js = P.out_paths("R2_proxy", a.n, True, a.outdir)
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    lats, _Lu = LO.load(a.b7)
    hl = list(AL.layer_mids("coarse"))
    u0 = AC.lattice_coef(lat, hl)
    f = {o: AC.lattice_coef(lats[o], hl) for o in ("E", "W", "N", "S")}
    k = a.delta_km / (2.0 * LO.L_KM)

    def ucoef(l, s, ph):
        r = np.radians(ph)
        return u0(l, s, ph) + k * (np.sin(r) * (f["E"](l, s, ph) - f["W"](l, s, ph))
                                   + np.cos(r) * (f["N"](l, s, ph) - f["S"](l, s, ph)))
    ref = AL.cells(I0, mu0, sv, lat, ks, a.n, "coarse")
    mv = P.move(AC.cells(I0, mu0, sv, ks, a.n, ucoef=ucoef), ref)
    scale = {f"{d:g} km": mv["max"] * d / a.delta_km for d in (0.5, 1, 2, 4)}
    res = {"n": a.n, "preview": True, "estimate_not_measurement": True,
           "delta_km": a.delta_km, "move_per_delta": mv, "scaled_max": scale,
           "limits": {"G2.4(c1)": 5e-3, "G2.12/G2.13": 1e-3},
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    L = P.header("R2 proxy: the first-order term of stage 2 for an assumed mean "
                 "offset", os.path.abspath(__file__), True, a.n)
    L += ["An estimate, not a measurement: the mean offset ⟨δ⟩ is assumed, along the "
          "horizontal projection of each line (away from the site); its sign and its "
          "profile per layer, species and energy are what the stage-2 solve gives.",
          "", f"Per {a.delta_km:g} km of mean offset: largest |ΔK|/K {P.fmt(mv)}; "
          f"cells above 0.1%: {mv['n_above_1e-3']}; largest per band "
          + ", ".join(f"{x:.1e}" for x in mv["max_per_band"]) + "; per row "
          + ", ".join(f"{x:.1e}" for x in mv["max_per_row"]) + ".", "",
          "Scaled (linear): " + ", ".join(f"⟨δ⟩ = {k2}: {v:.3%}"
                                         for k2, v in scale.items())
          + " (limits beside: 0.5% of G2.4(c1); 0.1% of G2.12 and G2.13).", "",
          "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


if __name__ == "__main__":
    sys.exit(main())
