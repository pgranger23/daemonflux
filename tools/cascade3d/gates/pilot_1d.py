"""D1, D2, D3 of phase 1d (reported): the cause of T2's floor, a scaled analog of the
full family, and the number of tables against the rank.
``$N3/c2/solver/stageA/PHASE_1D_PLAN.md``.

Usage::

    taskset -c C /usr/bin/time -v -o T $PY gates/pilot_1d.py FAMILY OUTDIR
        FAMILY: d2, d1i, d1ii, c2counts
"""

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import pilot_g211 as P  # noqa: E402

DIRS6 = ("E", "W", "N", "S", "up", "down")
DIRS4 = ("E", "W", "N", "S")


def cpu():
    t = os.times()
    return t.user + t.system


def build(cs, phis, hs, offs, vertical=True):
    out = []
    for c in cs:
        for phi in phis:
            for h in hs:
                for o, L in offs:
                    out.append((c, float(phi), h, o, L))
    if vertical:
        for h in hs:
            for o, L in offs:
                out.append((1.0, 0.0, h, o, L))
    return out


def offsets(dirs, lengths):
    return [(None, 0.0)] + [(o, L) for L in lengths for o in dirs]


def families(name):
    if name == "d2":
        tr = build((0.0, 0.1, 0.3), range(0, 360, 60),
                   (0.0, 0.8, 1.6, 3.2, 4.8, 6.4, 8.0), offsets(DIRS6, (10.0,)))
        ho = build((0.05, 0.2), (30.0, 150.0, 270.0), (2.4, 5.6),
                   offsets(DIRS6, (5.0, 10.0, 20.0)), vertical=False)
        return tr, ho, 4.0
    if name == "d1i":
        tr = build((0.0, 0.1, 0.3), range(0, 360, 60), (0.0, 3.0, 6.0, 9.0, 12.0),
                   offsets(DIRS4, (25.0,)))
        ho = build((0.05, 0.2), (30.0, 150.0, 270.0), (1.5, 4.5, 7.5, 10.5),
                   offsets(DIRS4, (12.5, 25.0)), vertical=False)
        return tr, ho, 2.0
    if name == "d1ii":
        tr = build((0.0, 0.1, 0.3), range(0, 360, 60), (0.0, 0.75, 1.5, 2.25, 3.0),
                   offsets(DIRS6, (25.0,)))
        ho = build((0.05, 0.2), (30.0, 150.0, 270.0), (0.375, 1.125, 1.875, 2.625),
                   offsets(DIRS6, (12.5, 25.0)), vertical=False)
        return tr, ho, 2.0
    raise SystemExit(name)


def above_ground(B, FM, m):
    try:
        FM.offset_point(B.pos_from_xy(0.0, 0.0)[0], m[2], m[1], m[0], m[3], m[4])
        return True
    except ValueError:
        return False


def counts(tw):
    """Tables with any weight, and the number holding 99% of it."""
    w = np.sort(tw[tw > 0])[::-1]
    c = np.cumsum(w) / w.sum()
    return int(w.size), int(np.searchsorted(c, 0.99) + 1)


def first_below(v, tol):
    for r, x in enumerate(v):
        if x <= tol:
            return r
    return None


def cmd_family(name, out):
    import boundary as B
    import family as FM

    js = os.path.join(out, f"{name}.json")
    if os.path.exists(js):
        raise SystemExit(f"{js} exists")
    c0 = cpu()
    cx = P.Ctx()
    g = B.LocationGrid(2.5, 10.0)
    Fst = P.stack(P.forb_tables(B, g), g)
    tr, ho, radius = families(name)
    left = [m for m in tr + ho if not above_ground(B, FM, m)]
    tr = [m for m in tr if above_ground(B, FM, m)]
    ho = [m for m in ho if above_ground(B, FM, m)]
    fam_w = np.zeros(g.n)
    per = []

    def mem(m):
        tw = np.zeros(g.n)
        f = FM.member_many(*m, Fst, g, cx.nodes, radius_deg=radius, n_quad=P.NQUAD,
                           table_w=tw)
        per.append(counts(tw))
        fam_w[:] += tw
        return f

    Ftr = np.stack([mem(m) for m in tr])
    Fho = np.stack([mem(m) for m in ho])
    t_mem = cpu() - c0
    res = P.rank_scan(cx, Ftr, Fho)
    sv = np.asarray(res["sv"])
    res.update({"family": name, "radius": radius, "n_quad": P.NQUAD,
                "left_out": left, "members_cpu_s": t_mem,
                "r_rounding_1e-12": first_below(sv, 1e-12),
                "tables_per_member_any": [int(np.min([p[0] for p in per])),
                                          float(np.mean([p[0] for p in per])),
                                          int(np.max([p[0] for p in per]))],
                "tables_per_member_99pct": [int(np.min([p[1] for p in per])),
                                            float(np.mean([p[1] for p in per])),
                                            int(np.max([p[1] for p in per]))],
                "tables_family_any": int(np.sum(fam_w > 0)),
                "tables_family_99pct": counts(fam_w)[1],
                "cpu_s": cpu() - c0, "command": " ".join(sys.argv)})
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    keys = ("r_entry_1e-3", "r_entry_3e-3", "r_K_1e-3", "r_K_5e-3",
            "r_rounding_1e-12", "tables_per_member_any", "tables_family_any",
            "n_train", "n_held")
    print(json.dumps({k: res[k] for k in keys}))


def cmd_c2counts(out):
    """Tables with weight for the low-altitude family of C2 (grid A, 128 points):
    its first 30 training members, weights only."""
    import boundary as B
    import family as FM
    import pilot_1c as Q

    js = os.path.join(out, "c2counts.json")
    if os.path.exists(js):
        raise SystemExit(f"{js} exists")
    c0 = cpu()
    g = B.LocationGrid((5.0, 2.5), 10.0)
    nodes = B.line_nodes()
    nn = nodes["kind"].size
    Fz = np.zeros((g.n, nn, 36, 1))
    tr, _ho = Q.c2_members()
    res = {}
    for radius in (2.0, 4.0, 6.0):
        fam_w = np.zeros(g.n)
        per = []
        for m in tr[:30]:
            tw = np.zeros(g.n)
            FM.member_many(*m, Fz, g, nodes, radius_deg=radius, n_quad=Q.NQ,
                           table_w=tw)
            per.append(counts(tw))
            fam_w += tw
        d = np.load(os.path.join(out, "..", "pilot1c", f"c2_r{int(radius)}.npz"))
        r = json.loads(str(d["res"]))
        sv = np.asarray(r["sv"])
        res[f"r{int(radius)}"] = {
            "tables_per_member_any": float(np.mean([p[0] for p in per])),
            "tables_per_member_99pct": float(np.mean([p[1] for p in per])),
            "tables_family_any_first30": int(np.sum(fam_w > 0)),
            "r_rounding_1e-12": first_below(sv, 1e-12), "n_train": r["n_train"],
            "r_3e-3": r["r_3e-3"], "r_1e-3": r["r_1e-3"]}
    res["cpu_s"] = cpu() - c0
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


def main():
    a = sys.argv[1:]
    os.makedirs(a[1], exist_ok=True)
    if a[0] == "c2counts":
        return cmd_c2counts(a[1])
    return cmd_family(a[0], a[1])


if __name__ == "__main__":
    main()
