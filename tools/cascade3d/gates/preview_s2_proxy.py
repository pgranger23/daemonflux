"""Order S, S2: zero-solve proxies of the first-order term of stage 2 at n = 7, with
the vertical part (preview; an estimate, not a measurement;
``stageB/STAGE2_DESIGN_v2.md`` section 4).

Each node's coefficients shifted by an assumed mean offset of the point where the
deficit is read, in the scheme's reading of the lattice (Catmull-Rom):
- vertical: u + ⟨δz⟩ ∂_z u, with ∂_z u the derivative of the member at a fixed
  position and frame (the registered lattice at the neighbouring altitudes, s
  rescaled so that the node's displacement alpha stays fixed);
- horizontal along the line's azimuth: u + ⟨δ⟩ ∂_ŝ u from the offset lattice (E, W,
  N, S; as ``preview_r2_proxy.py`` but in the scheme's reading).
The response per km of mean offset is linear and scales with the assumption.
Writes ``stageB/preview_n07/S2_proxy_n07_preview.*``.

Usage::

    taskset -c 18 $PY tools/cascade3d/gates/preview_s2_proxy.py --n 7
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


def dz_coef(lat, hl):
    """∂_z u at a fixed position and frame, per layer l at (s, phi): central
    differences over the neighbouring lattice altitudes (one-sided at the ends),
    s rescaled to keep alpha = s alpha(0, h_l); s beyond 1 is clipped (and
    counted)."""
    import family_b as FB
    import lattice_interp as LI

    hh = lat[2]
    ks = [int(np.argmin(np.abs(hh - h))) for h in hl]
    clipped = [0]

    def u(l, s, phi):
        k = ks[l]
        k0, k1 = max(k - 1, 0), min(k + 1, hh.size - 1)
        a = s * FB.alpha_of_c(0.0, hh[k])
        vals = []
        for kk in (k0, k1):
            sk = a / FB.alpha_of_c(0.0, hh[kk]) if hh[kk] > 0 else 0.0
            if sk > 1.0:
                clipped[0] += 1
                sk = 1.0
            vals.append(LI.catmull_rom(lat, sk, phi, kk))
        return (vals[1] - vals[0]) / (hh[k1] - hh[k0])
    return u, clipped


def main(argv=None):
    import assemble_coef as AC
    import assemble_local as AL
    import lattice_interp as LI
    import lattice_offset as LO

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    ap.add_argument("--b7", default=os.path.join(BC.S, "stageB", "b7"))
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args(argv)
    md, js = P.out_paths("S2_proxy", a.n, True, a.outdir)
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    hl = list(AL.layer_mids("coarse"))
    u0 = LI.coef(lat, hl, "catmull_rom")
    ref = AC.cells(I0, mu0, sv, ks, a.n, ucoef=u0)
    dz, clipped = dz_coef(lat, hl)
    vert = P.move(AC.cells(I0, mu0, sv, ks, a.n,
                           ucoef=lambda l, s, ph: u0(l, s, ph) + dz(l, s, ph)), ref)
    lats, _Lu = LO.load(a.b7)
    f = {o: LI.coef(lats[o], hl, "catmull_rom") for o in ("E", "W", "N", "S")}
    k = 1.0 / (2.0 * LO.L_KM)

    def uh(l, s, ph):
        r = np.radians(ph)
        return u0(l, s, ph) + k * (np.sin(r) * (f["E"](l, s, ph) - f["W"](l, s, ph))
                                   + np.cos(r) * (f["N"](l, s, ph) - f["S"](l, s, ph)))
    hor = P.move(AC.cells(I0, mu0, sv, ks, a.n, ucoef=uh), ref)
    res = {"n": a.n, "preview": True, "estimate_not_measurement": True,
           "reading": "catmull_rom", "per_km_vertical": vert,
           "per_km_horizontal_along_line": hor, "dz_clipped_reads": clipped[0],
           "limits": {"G2.4(c1)": 5e-3, "G2.12/G2.13": 1e-3},
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    L = P.header("S2 proxy: the first-order term of stage 2 for an assumed mean "
                 "offset, vertical and horizontal", os.path.abspath(__file__), True,
                 a.n)
    L += ["An estimate, not a measurement: the mean offset of the point where the "
          "deficit is read is assumed; its sign and its profile per layer, species "
          "and energy are what the stage-2 solve gives. The lattices are read in "
          "the scheme's setting (Catmull-Rom).", ""]
    for name, mv in (("1 km vertical (fixed position and frame)", vert),
                     ("1 km horizontal along the line's azimuth", hor)):
        L += [f"Per {name}: largest |ΔK|/K {P.fmt(mv)}; cells above 0.1%: "
              f"{mv['n_above_1e-3']}; largest per row (cos Z 0 → 1) "
              + ", ".join(f"{x:.1e}" for x in mv["max_per_row"]) + "; per band "
              + ", ".join(f"{x:.1e}" for x in mv["max_per_band"]) + ".", ""]
    L += [f"Reads of the vertical derivative clipped at s = 1: {clipped[0]}.", "",
          "Limits beside: 0.5% of G2.4(c1); 0.1% of G2.12 and G2.13.", "",
          "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


if __name__ == "__main__":
    sys.exit(main())
