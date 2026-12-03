"""Order T, T2 (addendum to the second note of stage 2): the zero-solve proxy of the
first-order term at n = 7, split by vector and by azimuth order (preview; an
estimate, not a measurement).

As ``preview_s2_proxy.py`` (1 km of assumed mean offset, the scheme's reading), with
one change asked by point 3 of the manager's review: where the central difference of
∂_z u would read the lower altitude beyond s = 1, a one-sided difference towards the
higher altitude (where s' < s) takes its place; the reads of each kind are counted and
no read is clipped.  The split: the contribution of the offset to each single vector
j (the change of its part only) and to each azimuth order m of the tangents (the
tangents of other orders left out of the change), as the largest |ΔK|/K it gives
alone.  Writes ``stageB/preview_n07/T2_proxy_split_n07_preview.*``.

Usage::

    taskset -c 8 $PY tools/cascade3d/gates/preview_t2_proxy_split.py --n 7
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


def dz_coef_onesided(lat, hl):
    """∂_z u at a fixed position and frame: central difference, or one-sided towards
    the higher altitude where the lower read would lie beyond s = 1."""
    import family_b as FB
    import lattice_interp as LI

    hh = lat[2]
    ks = [int(np.argmin(np.abs(hh - h))) for h in hl]
    count = {"central": 0, "one_sided_up": 0, "one_sided_top": 0}

    def s_at(a, kk):
        return a / FB.alpha_of_c(0.0, hh[kk]) if hh[kk] > 0 else 0.0

    def u(l, s, phi):
        k = ks[l]
        a = s * FB.alpha_of_c(0.0, hh[k])
        k0, k1 = max(k - 1, 0), min(k + 1, hh.size - 1)
        s0, s1 = s_at(a, k0), s_at(a, k1)
        if k1 == k:                                     # the top altitude
            count["one_sided_top"] += 1
            return ((LI.catmull_rom(lat, s, phi, k) - LI.catmull_rom(lat, s0, phi, k0))
                    / (hh[k] - hh[k0]))
        if s0 > 1.0:                                    # the lower read beyond s = 1
            count["one_sided_up"] += 1
            return ((LI.catmull_rom(lat, s1, phi, k1) - LI.catmull_rom(lat, s, phi, k))
                    / (hh[k1] - hh[k]))
        count["central"] += 1
        return ((LI.catmull_rom(lat, s1, phi, k1) - LI.catmull_rom(lat, s0, phi, k0))
                / (hh[k1] - hh[k0]))
    return u, count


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
    md, js = P.out_paths("T2_proxy_split", a.n, True, a.outdir)
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    hl = list(AL.layer_mids("coarse"))
    u0 = LI.coef(lat, hl, "catmull_rom")
    dz, count = dz_coef_onesided(lat, hl)
    lats, _Lu = LO.load(a.b7)
    f = {o: LI.coef(lats[o], hl, "catmull_rom") for o in ("E", "W", "N", "S")}
    kh = 1.0 / (2.0 * LO.L_KM)

    def uh(l, s, ph):
        r = np.radians(ph)
        return u0(l, s, ph) + kh * (np.sin(r) * (f["E"](l, s, ph) - f["W"](l, s, ph))
                                    + np.cos(r) * (f["N"](l, s, ph) - f["S"](l, s, ph)))

    def uv(l, s, ph):
        return u0(l, s, ph) + dz(l, s, ph)

    out = {}
    for name, uc in (("vertical", uv), ("horizontal", uh)):
        b0, p0 = AC.iaz_parts(I0, mu0, sv, a.n, "coarse", ucoef=u0)
        _b1, p1 = AC.iaz_parts(I0, mu0, sv, a.n, "coarse", ucoef=uc)
        ref = AL.cells_from(mu0, b0 + p0.sum(0), ks)
        full = P.move(AL.cells_from(mu0, b0 + p1.sum(0), ks), ref)
        by_vec = [P.move(AL.cells_from(mu0, b0 + p0.sum(0) + (p1[j] - p0[j]), ks),
                         ref)["max"] for j in range(a.n)]
        tl = sv[0][2]
        by_order = []
        for m in range(9):
            keep = np.array([t[0] == m for t in tl])
            svm = [(j, sc, t_, d * keep[None, :, None, None, None])
                   for j, sc, t_, d in sv]
            _bm, q0 = AC.iaz_parts(I0, mu0, svm, a.n, "coarse", ucoef=u0)
            _bm, q1 = AC.iaz_parts(I0, mu0, svm, a.n, "coarse", ucoef=uc)
            by_order.append(P.move(AL.cells_from(mu0, b0 + p0.sum(0)
                                                 + (q1 - q0).sum(0), ks), ref)["max"])
        out[name] = {"full": full, "by_vector": by_vec, "by_order": by_order}
    res = {"n": a.n, "preview": True, "estimate_not_measurement": True,
           "dz_reads": count, "split": out, "limits": {"G2.12/G2.13": 1e-3},
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    L = P.header("T2: the proxy of stage 2 split by vector and azimuth order",
                 os.path.abspath(__file__), True, a.n)
    L += ["An estimate: the response to 1 km of assumed mean offset. The vertical "
          "derivative with one-sided differences where the central read would lie "
          f"beyond s = 1 (reads: {count}).", ""]
    for name, r in out.items():
        L += [f"{name}: all vectors {P.fmt(r['full'])}; by vector j = 0..{a.n - 1}: "
              + ", ".join(f"{x:.2e}" for x in r["by_vector"]) + "; by azimuth order "
              "m = 0..8: " + ", ".join(f"{x:.2e}" for x in r["by_order"]) + ".", ""]
    L += ["Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


if __name__ == "__main__":
    sys.exit(main())
