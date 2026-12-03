"""G2.15(a2), the toy of stage 2 on the sphere (code gate; registered in
``stageA/GATES_STAGE_A_2d.md``, quoted verbatim in the result; toy
``stage2_toy_sphere.py``; the flat toy of (a1), ``stage2_toy.py``, unchanged, for the
flat limit of test 1).

The kernels are those of (a1) (``g2_15a.toy_params``: the defaults of
``kernelset.toy_cascade``).  D linear: 1 + 0.005 a (a the arc in km on the top
circle).  The direction grid of tests 1, 3, 4, 5: 360 directions, step 1 deg, offset
1/2 deg; the step along a line ds = dz min(1 / |Omega_z|, 20) (the toy's).
- The cut (per test, per node): field of stage 1 > 1e-3 of its largest value and
  |e1| >= 1% of the field, on the test's finest grid: test 1 at 64 R_E, dz 0.025;
  test 3 dz 0.025; test 4 at 150 km (the decay length where its limits stand), dz
  0.05, held at 75 and 37.5 km; test 5 at 4L, dz 0.025.
- Test 1: dz 0.05 at every radius; 64 R_E also at 0.025 (the change at a halving);
  the flat toy at 360 directions (the same grid), dz 0.05 and 0.025.
- Test 2: forward only; 90, 180, 360, 720 directions (offset 1/4 deg, nested) with dz
  0.2, 0.1, 0.05, 0.025 km.
- Test 3: dz 0.025 (finest) and 0.05.  Test 4: dz 0.05.  Test 5: dz 0.025, and 0.05
  for the change at a halving.
- The variants F0, F1, F2, F as registered; F2d and Fd (the gradient that this stage
  1 leaves to the term, see the toy) are reported, never read by a limit.

One result file ``gates/G2.15a2/G2.15a2.md`` + ``.json``, never overwritten
(``--outdir`` for a dry run).  Exit 0 pass, 1 fail, 2 refused.

Usage::

    OMP_NUM_THREADS=1 taskset -c 8-19 $PY tools/cascade3d/gates/g2_15a2.py \
        [--outdir DIR] [--procs 12]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import g2_15a as A1  # noqa: E402
import stage2_toy as FT  # noqa: E402
import stage2_toy_sphere as T  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
COPY = os.path.join(S, "stageA", "GATES_STAGE_A_2d.md")
OUTDIR = os.path.join(S, "gates", "G2.15a2")
R_E = 6371.0
GAMMA = A1.GAMMA
HS = (20.0, 30.0)
H4 = (20.0, 30.0, 40.0)
DZ, DZ_FINE = 0.05, 0.025
RADII = tuple(2 ** k for k in range(7))           # x R_E
DEC4 = (150.0, 75.0, 37.5)
GRIDS2 = ((90, 0.2), (180, 0.1), (360, 0.05), (720, 0.025))
OFF2 = 0.25
QA, QL = A1.QA, A1.QL
Q_MAX = 0.03
VAR4 = ("F0", "F1", "F2", "F")
VREP = T.VARIANTS


def gate_text(path=COPY):
    s = open(path).read()
    i = s.index("**G2.15(a2) The toy of stage 2 on the sphere (code gate).**")
    j = s.index("**Order V, second part", i)
    return s[i:j].rstrip()


def select(s1, e1):
    return A1.select(s1, e1)


def bnds_of(name):
    lin = T.D_linear(GAMMA)
    if name == "lin":
        return [lin]
    if name == "all":
        return [lin] + [T.D_quadratic(QA, L) for L in QL]
    if name == "fwd":
        return [lin, (T.D_const()[0], None)]
    raise ValueError(name)


def job(spec):
    """One configuration of the sphere toy (or of the flat toy)."""
    t0 = time.process_time()
    p = spec["p"]
    if spec["kind"] == "flat":
        t = FT.Toy(n_dir=360, **p)
        b, db = FT.boundary_linear(GAMMA)
        ref = FT.reference(t, spec["h"], b, spec["dz"])
        tm = FT.terms(t, spec["h"], b, db, spec["dz"])
        out = [{"ref": ref, "s1": tm["stage1"], "F": tm["B"]}]
    else:
        kw = dict(lam_p=p["lam_p"], g=p["g"], kappa=p["kappa"],
                  dec_len_km=spec["dec"], R=spec["R"])
        if spec["kind"] == "fwd":
            kw.update(forward_only=True, n_dir=spec["n_dir"], psi_offset_deg=OFF2)
        t = T.SToy(**kw)
        out = t.node_field(spec["h"], spec["dz"], bnds_of(spec["bnds"]))
    out = [{k: np.asarray(v).tolist() for k, v in o.items()} for o in out]
    return {"spec": {k: v for k, v in spec.items() if k != "p"}, "out": out,
            "cpu_s": time.process_time() - t0}


def specs(p):
    L = []
    for h in HS:
        for dz in (DZ, DZ_FINE):
            L.append(dict(kind="sph", R=R_E, dec=p["dec_len_km"], h=h, dz=dz,
                          bnds="all"))
        for r in RADII[1:]:
            L.append(dict(kind="sph", R=R_E * r, dec=p["dec_len_km"], h=h, dz=DZ,
                          bnds="lin"))
        L.append(dict(kind="sph", R=R_E * RADII[-1], dec=p["dec_len_km"], h=h,
                      dz=DZ_FINE, bnds="lin"))
        for dz in (DZ, DZ_FINE):
            L.append(dict(kind="flat", h=h, dz=dz))
        for dec in (p["dec_len_km"], 150.0):
            for nd, dz in GRIDS2:
                L.append(dict(kind="fwd", R=R_E, dec=dec, h=h, dz=dz, n_dir=nd,
                              bnds="fwd"))
    for h in H4:
        for dec in DEC4:
            L.append(dict(kind="sph", R=R_E, dec=dec, h=h, dz=DZ, bnds="lin"))
    for s in L:
        s["p"] = p
    # the longest first
    L.sort(key=lambda s: -(1 if s["kind"] == "flat" else (s["dec"] / 4.0) ** 0.3
                           / s["dz"] * (1 if s["kind"] == "sph" else 0.01)))
    return L


def key(s):
    return tuple((k, s[k]) for k in sorted(s) if k != "p")


def run_all(p, procs):
    L = specs(p)
    if procs > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(job, L, chunksize=1)
    else:
        res = [job(s) for s in L]
    db = {}
    for r in res:
        db[key(r["spec"])] = [{k: np.asarray(v) for k, v in o.items()}
                              for o in r["out"]]
    return db, float(sum(r["cpu_s"] for r in res))


def get(db, **kw):
    for k, v in db.items():
        d = dict(k)
        if all(d.get(a) == b for a, b in kw.items()):
            return v
    raise KeyError(kw)


def mx(x):
    x = np.asarray(x)
    return float(np.max(np.abs(x))) if x.size else float("nan")


# ------------------------------------------------------------------ tests
def test1(db, p, h, t):
    dec = p["dec_len_km"]
    X = {}
    for r in RADII:
        o = get(db, kind="sph", R=R_E * r, dec=dec, h=h, dz=DZ)[0]
        X[r] = {"e1": o["ref"] - o["s1"], "F": o["F"]}
    of = get(db, kind="sph", R=R_E * 64, dec=dec, h=h, dz=DZ_FINE)[0]
    cut = select(of["s1"], of["ref"] - of["s1"])
    X64f = {"e1": of["ref"] - of["s1"], "F": of["F"]}
    fl = {dz: get(db, kind="flat", h=h, dz=dz)[0] for dz in (DZ, DZ_FINE)}
    Xfl = {dz: {"e1": fl[dz]["ref"] - fl[dz]["s1"], "F": fl[dz]["F"]}
           for dz in (DZ, DZ_FINE)}
    e = T.elevation(t)
    with np.errstate(divide="ignore"):
        tan2 = np.tan(e) ** 2
    out = {"n_cut": int(cut.sum()), "a": {}, "b": {}}
    ok = True
    for xn in ("e1", "F"):
        rows = []
        for r in RADII[:5]:
            q = (t.Hs / (R_E * r)) / tan2
            Sr = cut & (q <= Q_MAX)
            d1 = X[r][xn] - X[2 * r][xn]
            d2 = X[2 * r][xn] - X[4 * r][xn]
            row = {"R_over_RE": r, "n_S": int(Sr.sum())}
            if Sr.any():
                ratio = mx(d1[Sr]) / mx(d2[Sr])
                big = Sr & (np.abs(d2) >= 0.1 * mx(d2[Sr]))
                pr = d1[big] / d2[big]
                row.update(ratio=ratio, ok=bool(1.7 <= ratio <= 2.3),
                           by_dir_min=float(pr.min()), by_dir_max=float(pr.max()),
                           n_by_dir=int(big.sum()))
                ok &= row["ok"]
            rows.append(row)
        out["a"][xn] = rows
        S32 = cut & ((t.Hs / (R_E * 32)) / tan2 <= Q_MAX)
        lhs = mx((X[64][xn] - Xfl[DZ][xn])[S32])
        rem = mx((X[32][xn] - X[64][xn])[S32])
        cfl = mx((Xfl[DZ][xn] - Xfl[DZ_FINE][xn])[S32])
        c64 = mx((X[64][xn] - X64f[xn])[S32])
        rhs = 2 * rem + 2 * (cfl + c64)
        okb = bool(S32.any() and lhs <= rhs)
        out["b"][xn] = {"n_S32": int(S32.sum()), "lhs": lhs, "rhs": rhs,
                        "X32_minus_X64": rem, "flat_step_change": cfl,
                        "X64_step_change": c64, "ok": okb}
        ok &= okb
    out["ok"] = bool(ok)
    return out


def test2(db, p, h):
    res = {}
    for dec in (p["dec_len_km"], 150.0):
        per = []
        fin = get(db, kind="fwd", dec=dec, h=h, n_dir=GRIDS2[-1][0])[1]["W"]
        t_c = T.SToy(n_dir=GRIDS2[0][0], psi_offset_deg=OFF2, forward_only=True)
        idx_f = np.rint((np.degrees(t_c.psi) + 180 - OFF2) / (360 / GRIDS2[-1][0]))
        read_c = fin[idx_f.astype(int)] > 1e-3 * np.nanmax(fin)
        for nd, dz in GRIDS2:
            o, w = get(db, kind="fwd", dec=dec, h=h, n_dir=nd)
            idx = np.rint((np.degrees(t_c.psi) + 180 - OFF2) / (360 / nd)).astype(int)
            ii = idx[read_c]
            W = w["W"][ii]
            row = {"n_dir": nd, "dz": dz, "n_read": int(read_c.sum())}
            for v in VREP:
                row["T_" + v] = float(np.max(np.abs(o[v][ii]) / W))
                row["src_" + v] = float(np.max(o["src_" + v][ii] / W))
            row["e1_over_W"] = float(np.max(np.abs(o["ref"][ii] - o["s1"][ii]) / W))
            per.append(row)
        res[str(dec)] = per
    tf = [r["T_F"] for r in res[str(p["dec_len_km"])]]

    def met(a, b, f):
        return bool(b < 1e-10 or f(a, b))
    oka = (met(tf[0], tf[1], lambda a, b: b <= a)
           and met(tf[1], tf[2], lambda a, b: a >= 3 * b)
           and met(tf[2], tf[3], lambda a, b: a >= 3 * b))
    f4 = res[str(p["dec_len_km"])][-1]
    f150 = res["150.0"][-1]
    okb = bool(f4["T_F1"] >= 10 * f4["T_F"])
    okc = bool(f150["T_F2"] >= 10 * f150["T_F"])
    return {"by_dec": res, "T_F_4km": tf,
            "T_F_ratios_4km": [tf[k] / tf[k + 1] for k in range(3)],
            "ok_a": bool(oka), "ok_b": okb, "ok_c": okc,
            "ok": bool(oka and okb and okc)}


def resid(o, v):
    return o["ref"] - o["s1"] - o[v]


def test3(db, p, h, t):
    dec = p["dec_len_km"]
    of = get(db, kind="sph", R=R_E, dec=dec, h=h, dz=DZ_FINE)[0]
    oc = get(db, kind="sph", R=R_E, dec=dec, h=h, dz=DZ)[0]
    cut = select(of["s1"], of["ref"] - of["s1"])
    lam = T.lam_set(t)
    out = {"n_cut": int(cut.sum()), "n_lam_in_cut": int(cut[lam].sum())}
    for name, o in (("fine", of), ("coarse", oc)):
        ae = np.abs(o["ref"] - o["s1"])[cut]
        out[name] = {v: float(np.max(np.abs(resid(o, v))[cut] / ae)) for v in VREP}
        out[name]["e1_rel_max"] = float(np.max(ae / np.abs(o["s1"][cut])))
    out["ok"] = bool(cut.any() and out["fine"]["F"] <= 0.02
                     and out["fine"]["F"] <= out["coarse"]["F"])
    return out


def test4(db, p, t):
    lam = T.lam_set(t)
    out = {}
    ok = True
    for h in H4:
        o150 = get(db, kind="sph", R=R_E, dec=DEC4[0], h=h, dz=DZ)[0]
        cut = select(o150["s1"], o150["ref"] - o150["s1"])
        rd = np.zeros(t.n, bool)
        rd[lam] = True
        rd &= cut
        row = {"n_lam_in_cut": int(rd.sum()), "by_dec": {}}
        for dec in DEC4:
            o = get(db, kind="sph", R=R_E, dec=dec, h=h, dz=DZ)[0]
            e1 = o["ref"] - o["s1"]
            own = select(o["s1"], e1)
            ae = np.abs(e1[rd])
            d = {"N_" + v: (float(np.max(np.abs(resid(o, v))[rd] / ae)) if rd.any()
                            else float("nan")) for v in VREP}
            d["F2_minus_F"] = float(np.max(np.abs(o["F2"] - o["F"])[rd] / ae)) \
                if rd.any() else float("nan")
            d["F1_minus_F"] = float(np.max(np.abs(o["F1"] - o["F"])[rd] / ae)) \
                if rd.any() else float("nan")
            d["n_lam_in_own_cut"] = int(own[lam].sum())
            row["by_dec"][str(dec)] = d
        b = row["by_dec"]
        row["ratio_N_F"] = [b[str(DEC4[k])]["N_F"] / b[str(DEC4[k + 1])]["N_F"]
                            for k in range(2)]
        row["ratio_F2_minus_F"] = [b[str(DEC4[k])]["F2_minus_F"]
                                   / b[str(DEC4[k + 1])]["F2_minus_F"]
                                   for k in range(2)]
        if h in HS:
            b0 = b[str(DEC4[0])]
            row["ok_a"] = bool(row["n_lam_in_cut"] >= 11)
            row["ok_b"] = bool(b0["F2_minus_F"] >= 0.05)
            row["ok_c"] = bool(b0["N_F"] <= b0["N_F2"])
            row["ok"] = bool(row["ok_a"] and row["ok_b"] and row["ok_c"])
            ok &= row["ok"]
        out[f"{h:g}"] = row
    out["ok"] = bool(ok)
    return out


def test5(db, p, h):
    dec = p["dec_len_km"]
    of = get(db, kind="sph", R=R_E, dec=dec, h=h, dz=DZ_FINE)
    oc = get(db, kind="sph", R=R_E, dec=dec, h=h, dz=DZ)
    f4 = of[1 + len(QL) - 1]
    cut = select(f4["s1"], f4["ref"] - f4["s1"])
    val = [mx(resid(of[1 + k], "F")[cut]) for k in range(len(QL))]
    chg = mx((resid(of[len(QL)], "F") - resid(oc[len(QL)], "F"))[cut])
    read = bool(val[-1] >= 3 * chg)
    return {"n_cut": int(cut.sum()), "value": val, "L_km": list(QL),
            "ratios": [val[k] / val[k + 1] for k in range(len(QL) - 1)],
            "change_at_4L_halving": chg, "ratios_read": read}


def test6():
    worst = {"toy": 0.0, "solver_azimuth": 0.0}
    arg = {}
    for m in range(1, 9):
        for mp in range(1, 9):
            for a in (0.3137, 1.234, -2.5):
                r = T.rotation_test(m, mp, alpha=a)
                for k in worst:
                    if r[k] > worst[k]:
                        worst[k] = r[k]
                        arg[k] = (m, mp, a)
    return {"worst": worst, "at": arg, "M": 8, "angles": [0.3137, 1.234, -2.5],
            "ok": bool(max(worst.values()) <= 1e-14)}


def fmt(x, f=".3g"):
    return format(x, f) if isinstance(x, float) else str(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--copy", default=COPY)
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    md, js = (os.path.join(a.outdir, "G2.15a2" + s) for s in (".md", ".json"))
    for q in (md, js):
        if os.path.exists(q):
            print(f"{q} exists; never overwritten")
            return 2
    text = gate_text(a.copy)
    p = A1.toy_params()
    db, cpu_jobs = run_all(p, a.procs)
    t = T.SToy()
    res = {"gate": "G2.15(a2)", "toy_params": p, "gamma_per_km": GAMMA,
           "grids": {"dz": DZ, "dz_fine": DZ_FINE, "n_dir": 360, "radii_RE": RADII,
                     "test2": GRIDS2, "test2_offset_deg": OFF2},
           "tests": {}, "cpu_s_jobs": cpu_jobs}
    ok = {}
    for h in HS:
        r1 = test1(db, p, h, t)
        r2 = test2(db, p, h)
        r3 = test3(db, p, h, t)
        r5 = test5(db, p, h)
        res["tests"][f"{h:g}"] = {"1": r1, "2": r2, "3": r3, "5": r5}
        ok[f"1_{h:g}"], ok[f"2_{h:g}"], ok[f"3_{h:g}"] = r1["ok"], r2["ok"], r3["ok"]
    r4 = test4(db, p, t)
    r6 = test6()
    res["tests"]["4"], res["tests"]["6"] = r4, r6
    ok["4"], ok["6"] = r4["ok"], r6["ok"]
    res["ok"] = ok
    res["verdict"] = "PASS" if all(ok.values()) else "FAIL"
    res["command"] = " ".join([os.path.basename(sys.executable)] + sys.argv)
    res["sha256"] = {"script": A1.sha256(os.path.abspath(__file__)),
                     "toy": A1.sha256(os.path.abspath(T.__file__)),
                     "flat_toy": A1.sha256(os.path.abspath(FT.__file__))}
    L = ["# G2.15(a2): the toy of stage 2 on the sphere (code gate)", "",
         "The text as registered (copy `stageA/GATES_STAGE_A_2d.md`):", "", text, "",
         f"## Result: **{res['verdict']}**", "",
         f"Toy: {json.dumps(p)}; D = 1 + {GAMMA} a [km]; 360 directions (1 deg, "
         f"offset 1/2 deg); dz {DZ} and {DZ_FINE} km (the step along a line "
         "dz min(1/|Omega_z|, 20)); the cuts as in the script's docstring. F0, F1, "
         "F2, F as registered; F2d, Fd reported only.", ""]
    for h in HS:
        q = res["tests"][f"{h:g}"]
        r1, r2, r3, r5 = q["1"], q["2"], q["3"], q["5"]
        L += [f"### Node h = {h:g} km", "", f"Test 1 (cut {r1['n_cut']} directions, "
              f"64 R_E, dz {DZ_FINE}):"]
        for xn in ("e1", "F"):
            for row in r1["a"][xn]:
                if row["n_S"]:
                    L.append(f"- (a) X = {xn}, R = {row['R_over_RE']} R_E, |S| = "
                             f"{row['n_S']}: ratio {row['ratio']:.3f} "
                             "(limits 1.7–2.3): "
                             f"{'ok' if row['ok'] else 'NOT met'}; by direction "
                             f"{row['by_dir_min']:.3f} to {row['by_dir_max']:.3f} "
                             f"({row['n_by_dir']} directions)")
                else:
                    L.append(f"- (a) X = {xn}, R = {row['R_over_RE']} R_E: S(R) "
                             "empty, not read")
            b = r1["b"][xn]
            L.append(f"- (b) X = {xn}, |S(32 R_E)| = {b['n_S32']}: |X(64) − X_flat| "
                     f"{b['lhs']:.3e} against {b['rhs']:.3e} "
                     f"(2 × {b['X32_minus_X64']:.3e} + 2 × "
                     f"({b['flat_step_change']:.3e} + {b['X64_step_change']:.3e}))"
                     f": {'ok' if b['ok'] else 'NOT met'}")
        nread = r2["by_dec"][str(p["dec_len_km"])][0]["n_read"]
        L += ["", f"Test 2 (forward only; {nread}"
              " read directions of the coarsest grid):"]
        for dec, rows in r2["by_dec"].items():
            for row in rows:
                L.append(f"- {float(dec):g} km, {row['n_dir']} dirs, dz {row['dz']}: "
                         + ", ".join(f"T({v}) {row['T_' + v]:.3e}" for v in VREP)
                         + "; sources " + ", ".join(f"{v} {row['src_' + v]:.2e}"
                                                    for v in VREP)
                         + f"; |e1|/W {row['e1_over_W']:.2e}")
        f4 = r2["by_dec"][str(p["dec_len_km"])][-1]
        f150 = r2["by_dec"]["150.0"][-1]
        L += [f"- (a) T(F) at 4 km: " + ", ".join(f"{x:.3e}" for x in r2["T_F_4km"])
              + "; ratios " + ", ".join(f"{x:.3f}" for x in r2["T_F_ratios_4km"])
              + " (no growth at the first halving, >= 3 at the next two; < 1e-10 "
              f"met): {'ok' if r2['ok_a'] else 'NOT met'}",
              f"- (b) 4 km finest: T(F1) {f4['T_F1']:.3e} >= 10 T(F) "
              f"{10 * f4['T_F']:.3e}: {'ok' if r2['ok_b'] else 'NOT met'}",
              f"- (c) 150 km finest: T(F2) {f150['T_F2']:.3e} >= 10 T(F) "
              f"{10 * f150['T_F']:.3e}: {'ok' if r2['ok_c'] else 'NOT met'}", "",
              f"Test 3 (cut {r3['n_cut']} directions, {r3['n_lam_in_cut']} of Λ): "
              f"|ref − (s1 + F)|/|e1| {r3['fine']['F']:.2%} at dz {DZ_FINE}, "
              f"{r3['coarse']['F']:.2%} at {DZ} (limits 2%, not larger): "
              f"{'ok' if r3['ok'] else 'NOT met'}; reported (fine / coarse): "
              + ", ".join(f"{v} {r3['fine'][v]:.2%} / {r3['coarse'][v]:.2%}"
                          for v in VREP)
              + f"; |e1| up to {r3['fine']['e1_rel_max']:.2%} of the field", "",
              f"Test 5 (cut {r5['n_cut']} at 4L; no limit): max |ref − (s1 + F)| "
              + ", ".join(f"{x:.3e}" for x in r5["value"]) + " at L = "
              + ", ".join(f"{x:g}" for x in QL) + " km; ratios "
              + ", ".join(f"{x:.3f}" for x in r5["ratios"])
              + "; change at 4L when the step is halved "
              + f"{r5['change_at_4L_halving']:.2e}; "
              + ("read" if r5["ratios_read"]
                 else "NOT read (value at 4L < 3 x change)"),
              ""]
    L += ["### Test 4, the turning (dz 0.05; Λ ∩ the cut at 150 km)", ""]
    for h in H4:
        row = r4[f"{h:g}"]
        L.append(f"- h = {h:g} km: {row['n_lam_in_cut']} of 22 Λ in the cut")
        for dec, d in row["by_dec"].items():
            L.append(f"  - {float(dec):g} km: " + ", ".join(
                f"N({v}) {d['N_' + v]:.2%}" for v in VREP)
                + f"; |F2 − F|/|e1| {d['F2_minus_F']:.2%}, |F1 − F|/|e1| "
                f"{d['F1_minus_F']:.2%}; Λ in its own cut {d['n_lam_in_own_cut']}")
        L.append("  - ratios between successive decay lengths: N(F) "
                 + ", ".join(f"{x:.3f}" for x in row["ratio_N_F"]) + "; |F2 − F| "
                 + ", ".join(f"{x:.3f}" for x in row["ratio_F2_minus_F"]))
        if h in HS:
            b0 = row["by_dec"][str(DEC4[0])]
            L.append(f"  - limits at 150 km: (a) {row['n_lam_in_cut']} >= 11: "
                     f"{'ok' if row['ok_a'] else 'NOT met'}; (b) |F2 − F|/|e1| "
                     f"{b0['F2_minus_F']:.2%} >= 5%: "
                     f"{'ok' if row['ok_b'] else 'NOT met'}"
                     f"; (c) N(F) {b0['N_F']:.2%} <= N(F2) {b0['N_F2']:.2%}: "
                     f"{'ok' if row['ok_c'] else 'NOT met'}")
    L += ["", f"### Test 6: largest error over m, m' = 1..8 and the angles "
          f"{r6['angles']}: toy {r6['worst']['toy']:.2e} at {r6['at']['toy']}, "
          f"solver azimuth (`boundary.fourier_sectors`, M = 8) "
          f"{r6['worst']['solver_azimuth']:.2e} at {r6['at']['solver_azimuth']} "
          f"(limit 1e-14): {'ok' if r6['ok'] else 'NOT met'}", "",
          "Pass items: " + ", ".join(f"{k} {'ok' if v else 'NOT met'}"
                                     for k, v in ok.items()), "",
          f"Core-s of the configurations: {cpu_jobs:.0f}.", "", "Command:", "",
          f"    {res['command']}", "",
          f"sha256: script {res['sha256']['script']}, toy {res['sha256']['toy']}, "
          f"flat toy {res['sha256']['flat_toy']}", ""]
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1, default=float)
    with open(md, "x") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
