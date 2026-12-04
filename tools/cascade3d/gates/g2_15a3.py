"""G2.15(a3), the corrected form of the term of stage 2 on the sphere (code gate;
registered in ``stageA/GATES_STAGE_A_2j.md``, quoted verbatim in the result; toy
``stage2_toy_form.py`` on the committed ``stage2_toy_sphere.py``; the flat toy of
(a1), unchanged, for the flat limit of test 1).  Steps and readings:
``stageB/stage2/toy_form/PLAN_Y1.md`` (written before the first run of this code).

- 360 directions (1 deg, offset 1/2 deg); ds = dz min(1/|Omega_z|, 20).
- Test 1: R_E x 1..64 at dz 0.05, 64 R_E also at 0.025 (the cut there); the flat toy
  at 360 directions, dz 0.05 and 0.025; nodes 20, 30 (40 reported).
- Test 2: forward only, (90, 0.2), (180, 0.1), (360, 0.05), (720, 0.025), offset
  1/4 deg; decay 4 and 150 km; nodes 20, 30 (40 reported).
- Test 3: dz 0.025 (finest, the cut) and 0.05; nodes 20, 30, 40; decay 8 and 16 km
  reported at dz 0.025 with their own cut.
- Test 4: decay 150, 75, 37.5 km, dz 0.05, the cut at 150 km held.
- Test 5: from the configurations of test 3; the cut at 4L, dz 0.025.
- Test 6: as (a2).  Test 7: node 30 km (20, 40 reported), dz 0.025, the base of
  test 3, 2 R_E, lam_p 45; the cut of the base held.  Test 8: ``out_of_plane_check``
  (eps 1e-5, 5e-6, 2.5e-6) and ``plane_check``.
- The variants: A, A0, B, the carried term (B on G(R), A elsewhere); F, Fd of (a2)
  reported.

One result file ``gates/G2.15a3/G2.15a3.md`` + ``.json``, never overwritten
(``--outdir`` for a dry run).  Exit 0 pass, 1 fail, 2 refused.

Usage::

    OMP_NUM_THREADS=1 taskset -c 4-7 $PY tools/cascade3d/gates/g2_15a3.py \
        [--outdir DIR] [--procs 4]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import g2_15a as A1  # noqa: E402
import g2_15a2 as A2  # noqa: E402
import stage2_toy as FT  # noqa: E402
import stage2_toy_form as TF  # noqa: E402
import stage2_toy_sphere as T  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
COPY = os.path.join(S, "stageA", "GATES_STAGE_A_2j.md")
OUTDIR = os.path.join(S, "gates", "G2.15a3")
R_E = 6371.0
GAMMA = A1.GAMMA
HS = (20.0, 30.0)
H3 = (20.0, 30.0, 40.0)
DZ, DZ_FINE = 0.05, 0.025
RADII = tuple(2 ** k for k in range(7))
DEC4 = (150.0, 75.0, 37.5)
DEC_REP = (8.0, 16.0)
GRIDS2 = A2.GRIDS2
OFF2 = A2.OFF2
QA, QL = A1.QA, A1.QL
Q_MAX = 0.03
V = TF.VARIANTS
EPS8 = (1e-5, 5e-6, 2.5e-6)


def gate_text(path=COPY):
    s = open(path).read()
    i = s.index("**G2.15(a3) The corrected form of the term of stage 2 on the sphere")
    j = s.index("**Order Y", i)
    return s[i:j].rstrip()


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
    t0 = time.process_time()
    p = spec["p"]
    if spec["kind"] == "flat":
        t = FT.Toy(n_dir=360, **p)
        b, db = FT.boundary_linear(GAMMA)
        ref = FT.reference(t, spec["h"], b, spec["dz"])
        tm = FT.terms(t, spec["h"], b, db, spec["dz"])
        out = [{"ref": ref, "s1": tm["stage1"], "F": tm["B"]}]
    else:
        kw = dict(lam_p=spec["lam"], g=p["g"], kappa=p["kappa"],
                  dec_len_km=spec["dec"], R=R_E * spec["R"])
        if spec["kind"] == "fwd":
            kw.update(forward_only=True, n_dir=spec["n_dir"], psi_offset_deg=OFF2)
        t = TF.FormToy(**kw)
        out = t.node_field(spec["h"], spec["dz"], bnds_of(spec["bnds"]))
    out = [{k: np.asarray(v) for k, v in o.items()} for o in out]
    return {"spec": {k: v for k, v in spec.items() if k != "p"}, "out": out,
            "cpu_s": time.process_time() - t0}


def sph(**kw):
    d = dict(kind="sph", R=1, dec=4.0, lam=90.0, bnds="lin")
    d.update(kw)
    return d


def specs(p):
    L = []
    for h in H3:
        for dz in (DZ, DZ_FINE):
            L.append(sph(h=h, dz=dz, bnds="all"))
        for r in RADII[1:]:
            L.append(sph(h=h, dz=DZ, R=r))
        L.append(sph(h=h, dz=DZ_FINE, R=64))
        for dz in (DZ, DZ_FINE):
            L.append(dict(kind="flat", h=h, dz=dz))
        for dec in DEC_REP:
            L.append(sph(h=h, dz=DZ_FINE, dec=dec))
        for dec in DEC4:
            L.append(sph(h=h, dz=DZ, dec=dec))
        L.append(sph(h=h, dz=DZ_FINE, R=2, tag="t7"))
        L.append(sph(h=h, dz=DZ_FINE, lam=45.0))
        for dec in (4.0, 150.0):
            for nd, dz in GRIDS2:
                L.append(dict(kind="fwd", R=1, dec=dec, lam=90.0, h=h, dz=dz,
                              n_dir=nd, bnds="fwd"))
    # one copy of each (test 1 at 2 R_E uses dz 0.05; test 7 dz 0.025: distinct)
    seen, U = set(), []
    for s in L:
        k = key(s)
        if k not in seen:
            seen.add(k)
            U.append(s)
    for s in U:
        s["p"] = p

    def cost(s):
        if s["kind"] == "flat":
            return 1.0
        if s["kind"] == "fwd":
            return 0.5
        return (s["dec"] / 4.0) ** 0.3 / s["dz"] * (1.3 if s["bnds"] == "all" else 1)
    U.sort(key=lambda s: -cost(s))
    return U


def key(s):
    return tuple((k, s[k]) for k in sorted(s) if k not in ("p", "tag"))


def run_all(p, procs):
    L = specs(p)
    if procs > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(job, L, chunksize=1)
    else:
        res = [job(s) for s in L]
    db = {key(r["spec"]): r["out"] for r in res}
    return db, float(sum(r["cpu_s"] for r in res))


def get(db, **kw):
    want = key(sph(**kw)) if kw.get("kind", "sph") == "sph" else None
    if want is not None and want in db:
        return db[want]
    for k, v in db.items():
        d = dict(k)
        if all(d.get(a) == b for a, b in kw.items()):
            return v
    raise KeyError(kw)


def mx(x):
    x = np.asarray(x)
    return float(np.max(np.abs(x))) if x.size else float("nan")


def toy_at(h, R=1):
    t = TF.FormToy(R=R_E * R)
    t.set_node(h)
    return t


def M(o, v, sel):
    if not np.any(sel):
        return float("nan")
    e1 = o["ref"] - o["s1"]
    return float(np.max(np.abs(e1 - o[v])[sel] / np.abs(e1[sel])))


def argdir(o, v, sel, t):
    if not np.any(sel):
        return None
    e1 = o["ref"] - o["s1"]
    x = np.where(sel, np.abs(e1 - o[v]) / np.abs(e1), -1)
    i = int(np.argmax(x))
    return {"psi_deg": round(float(np.degrees(t.psi[i])), 3),
            "elev_deg": round(float(np.degrees(T.elevation(t)[i])), 3),
            "down": bool(t.oz[i] < 0)}


# ------------------------------------------------------------------ tests
def test1(db, h):
    X, G = {}, {}
    for r in RADII:
        o = get(db, h=h, dz=DZ, R=r, bnds="all" if r == 1 else "lin")[0]
        t = toy_at(h, r)
        G[r] = TF.G_set(t)
        X[r] = {"e1": o["ref"] - o["s1"], "car": TF.carried(o, G[r]), "A": o["A"]}
    of = get(db, h=h, dz=DZ_FINE, R=64)[0]
    t64 = toy_at(h, 64)
    cut = A1.select(of["s1"], of["ref"] - of["s1"])
    X64f = {"e1": of["ref"] - of["s1"], "car": TF.carried(of, TF.G_set(t64)),
            "A": of["A"]}
    fl = {dz: get(db, kind="flat", h=h, dz=dz)[0] for dz in (DZ, DZ_FINE)}
    Xfl = {dz: {"e1": fl[dz]["ref"] - fl[dz]["s1"], "car": fl[dz]["F"],
                "A": fl[dz]["F"]} for dz in (DZ, DZ_FINE)}
    t1 = toy_at(h)
    with np.errstate(divide="ignore"):
        tan2 = np.tan(T.elevation(t1)) ** 2

    def S_(r):
        return cut & ((t1.Hs / (R_E * r)) / tan2 <= Q_MAX)

    out = {"n_cut": int(cut.sum()), "a": {}, "b": {}, "reported": {}}
    ok, empty = True, 0
    for xn in ("e1", "car", "A"):
        for withG in (True, False):
            rows = []
            for r in RADII[:5]:
                Sr = S_(r) & (G[r] if withG else True)
                d1 = X[r][xn] - X[2 * r][xn]
                d2 = X[2 * r][xn] - X[4 * r][xn]
                row = {"R_over_RE": r, "n_S": int(Sr.sum())}
                if Sr.any():
                    ratio = mx(d1[Sr]) / mx(d2[Sr])
                    big = Sr & (np.abs(d2) >= 0.1 * mx(d2[Sr]))
                    pr = d1[big] / d2[big]
                    row.update(ratio=ratio, ok=bool(1.7 <= ratio <= 2.3),
                               by_dir_min=float(pr.min()), by_dir_max=float(pr.max()))
                rows.append(row)
            S32 = S_(32) & (G[32] if withG else True)
            lhs = mx((X[64][xn] - Xfl[DZ][xn])[S32])
            rem = mx((X[32][xn] - X[64][xn])[S32])
            cfl = mx((Xfl[DZ][xn] - Xfl[DZ_FINE][xn])[S32])
            c64 = mx((X[64][xn] - X64f[xn])[S32])
            b = {"n_S32": int(S32.sum()), "lhs": lhs, "rhs": 2 * rem + 2 * (cfl + c64),
                 "X32_minus_X64": rem, "flat_step_change": cfl,
                 "X64_step_change": c64}
            b["ok"] = bool(S32.any() and lhs <= b["rhs"])
            tag = f"{xn}_{'G' if withG else 'noG'}"
            if withG and xn in ("e1", "car"):
                out["a"][xn], out["b"][xn] = rows, b
                n_empty = sum(1 for rw in rows if not rw["n_S"])
                empty = max(empty, n_empty)
                ok &= all(rw.get("ok", True) for rw in rows) and b["ok"]
            else:
                out["reported"][tag] = {"a": rows, "b": b}
    out["radii_with_empty_set_max"] = empty
    out["readable"] = bool(empty <= 2)
    out["ok"] = bool(ok and out["readable"])
    return out


def test2(db, h):
    res = {}
    t_c = TF.FormToy(n_dir=GRIDS2[0][0], psi_offset_deg=OFF2, forward_only=True)
    t_c.set_node(h)
    for dec in (4.0, 150.0):
        per = []
        fin = get(db, kind="fwd", dec=dec, h=h, n_dir=GRIDS2[-1][0])[1]["W"]
        idx_f = np.rint((np.degrees(t_c.psi) + 180 - OFF2)
                        / (360 / GRIDS2[-1][0])).astype(int)
        read_c = fin[idx_f] > 1e-3 * np.nanmax(fin)
        down_c = t_c.oz < 0
        for nd, dz in GRIDS2:
            o, w = get(db, kind="fwd", dec=dec, h=h, n_dir=nd)
            idx = np.rint((np.degrees(t_c.psi) + 180 - OFF2) / (360 / nd)).astype(int)
            ii, iid = idx[read_c], idx[read_c & down_c]
            iiu = idx[read_c & ~down_c]
            W = w["W"]
            row = {"n_dir": nd, "dz": dz, "n_read": int(read_c.sum()),
                   "n_read_down": int((read_c & down_c).sum())}
            for v in V:
                row["T_" + v] = float(np.max(np.abs(o[v][ii]) / W[ii]))
            row["T_B_down"] = float(np.max(np.abs(o["B"][iid]) / W[iid])) \
                if iid.size else float("nan")
            row["A_minus_Fd"] = float(np.max(np.abs(o["A"][ii] - o["Fd"][ii]) / W[ii]))
            e1 = o["ref"] - o["s1"]
            row["up_e1_minus_B"] = float(np.max(np.abs(e1[iiu] - o["B"][iiu])
                                                / W[iiu])) if iiu.size else None
            per.append(row)
        res[str(dec)] = per
    ta = [r["T_A"] for r in res["4.0"]]

    def met(a, b, f):
        return bool(b < 1e-10 or f(a, b))
    oka = (met(ta[0], ta[1], lambda a, b: b <= a)
           and met(ta[1], ta[2], lambda a, b: a >= 3 * b)
           and met(ta[2], ta[3], lambda a, b: a >= 3 * b))
    okb = all(r["T_B_down"] <= 1e-8 for r in res["4.0"])
    f150 = res["150.0"][-1]
    okc = bool(f150["T_A0"] >= 10 * f150["T_A"])
    return {"by_dec": res, "T_A_4km": ta, "ok_a": bool(oka), "ok_b": bool(okb),
            "ok_c": okc, "ok": bool(oka and okb and okc)}


def test3(db, h):
    t = toy_at(h)
    G = TF.G_set(t)
    lam = np.zeros(t.n, bool)
    lam[T.lam_set(t)] = True
    of = get(db, h=h, dz=DZ_FINE, bnds="all")[0]
    oc = get(db, h=h, dz=DZ, bnds="all")[0]
    cut = A1.select(of["s1"], of["ref"] - of["s1"])
    sets = {"cutG": cut & G, "cut_noG": cut & ~G, "cut": cut}
    out = {"n_cut": int(cut.sum()), "n_cutG": int((cut & G).sum()),
           "n_lam_in_cut": int((cut & lam).sum()),
           "n_lam_in_cutG": int((cut & G & lam).sum())}
    for name, o in (("fine", of), ("coarse", oc)):
        out[name] = {f"{v}|{sn}": M(o, v, sel) for v in V for sn, sel in sets.items()}
        out[name]["where"] = {f"{v}|{sn}": argdir(o, v, sel, t) for v in ("A", "B")
                              for sn, sel in sets.items()}
    rep = {}
    for dec in DEC_REP:
        o = get(db, h=h, dz=DZ_FINE, dec=dec)[0]
        c2 = A1.select(o["s1"], o["ref"] - o["s1"])
        rep[str(dec)] = {f"{v}|{sn}": M(o, v, sel) for v in ("A", "B", "Fd")
                         for sn, sel in {"cutG": c2 & G, "cut_noG": c2 & ~G,
                                         "cut": c2}.items()}
    out["decay_reported"] = rep

    def cond(sn):
        f, c = out["fine"][f"B|{sn}"], out["coarse"][f"B|{sn}"]
        return bool(f <= 0.02 and (f <= c or (f <= 0.002 and c <= 0.002)))
    out["readable"] = bool((cut & G).any())
    out["ok_a"] = bool(out["readable"] and cond("cutG"))
    out["ok_b"] = bool(cut.any() and cond("cut"))
    out["ok"] = bool(out["ok_a"] and out["ok_b"])
    return out


def test4(db):
    out, ok = {}, True
    for h in H3:
        t = toy_at(h)
        G = TF.G_set(t)
        lam = np.zeros(t.n, bool)
        lam[T.lam_set(t)] = True
        o150 = get(db, h=h, dz=DZ, dec=DEC4[0])[0]
        cut = A1.select(o150["s1"], o150["ref"] - o150["s1"])
        rd = lam & cut
        row = {"n_lam_in_cut": int(rd.sum()), "n_lam_in_cutG": int((rd & G).sum()),
               "by_dec": {}}
        for dec in DEC4:
            o = get(db, h=h, dz=DZ, dec=dec)[0]
            ae = np.abs(o["ref"] - o["s1"])
            d = {f"N_{v}": M(o, v, rd) for v in V}
            d.update({f"N_{v}_G": M(o, v, rd & G) for v in V})
            d["A0_minus_A"] = mx((o["A0"] - o["A"])[rd] / ae[rd]) if rd.any() \
                else float("nan")
            row["by_dec"][str(dec)] = d
        b0 = row["by_dec"][str(DEC4[0])]
        if h in HS:
            row["ok_a"] = bool(row["n_lam_in_cut"] >= 11)
            row["ok_b"] = bool(b0["A0_minus_A"] >= 0.05)
            row["ok_c"] = bool(b0["N_A"] <= b0["N_A0"])
            row["ok"] = bool(row["ok_a"] and row["ok_b"] and row["ok_c"])
            ok &= row["ok"]
        out[f"{h:g}"] = row
    out["ok"] = bool(ok)
    return out


def test5(db, h):
    t = toy_at(h)
    G = TF.G_set(t)
    of = get(db, h=h, dz=DZ_FINE, bnds="all")
    oc = get(db, h=h, dz=DZ, bnds="all")
    f4 = of[len(QL)]
    cut = A1.select(f4["s1"], f4["ref"] - f4["s1"])
    res = {"n_cut": int(cut.sum()), "n_cutG": int((cut & G).sum()), "L_km": list(QL)}
    for v in ("A", "B"):
        for sn, sel in (("cut", cut), ("cutG", cut & G)):
            if not sel.any():
                res[f"{v}|{sn}"] = None
                continue
            val = [mx((of[1 + k]["ref"] - of[1 + k]["s1"] - of[1 + k][v])[sel])
                   for k in range(len(QL))]
            r4f = of[len(QL)]["ref"] - of[len(QL)]["s1"] - of[len(QL)][v]
            r4c = oc[len(QL)]["ref"] - oc[len(QL)]["s1"] - oc[len(QL)][v]
            chg = mx((r4f - r4c)[sel])
            res[f"{v}|{sn}"] = {"value": val, "ratios": [val[k] / val[k + 1]
                                                         for k in range(2)],
                                "change_at_4L": chg, "read": bool(val[-1] >= 3 * chg)}
    return res


def test7(db, h):
    t = toy_at(h)
    base = get(db, h=h, dz=DZ_FINE, bnds="all")[0]
    cut = A1.select(base["s1"], base["ref"] - base["s1"])
    cf = {"base": base, "2R": get(db, h=h, dz=DZ_FINE, R=2)[0],
          "lam45": get(db, h=h, dz=DZ_FINE, lam=45.0)[0]}
    out = {"n_cut": int(cut.sum())}
    for k, o in cf.items():
        tt = toy_at(h, 2 if k == "2R" else 1)
        out[k] = {"r_A": M(o, "A", cut), "where_A": argdir(o, "A", cut, tt),
                  "M_B": M(o, "B", cut), "r_Fd": M(o, "Fd", cut)}
    out["ratio_2R"] = out["base"]["r_A"] / out["2R"]["r_A"]
    out["ratio_lam45"] = out["base"]["r_A"] / out["lam45"]["r_A"]
    out["ok"] = bool(out["ratio_2R"] >= 5 and out["ratio_lam45"] >= 5)
    del t
    return out


def test8():
    E = TF.out_of_plane_check(EPS8)
    r1, r2 = E[EPS8[0]] / E[EPS8[1]], E[EPS8[1]] / E[EPS8[2]]
    pc = TF.plane_check()
    return {"E": {str(k): v for k, v in E.items()}, "ratio_1e-5": r1,
            "ratio_5e-6": r2, "plane_rel": pc,
            "ok": bool(1.9 <= r1 <= 2.1 and 1.9 <= r2 <= 2.1 and pc <= 1e-12)}


def ok_s(b):
    return "ok" if b else "NOT met"


def pct(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3%}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--copy", default=COPY)
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    md, js = (os.path.join(a.outdir, "G2.15a3" + s) for s in (".md", ".json"))
    for q in (md, js):
        if os.path.exists(q):
            print(f"{q} exists; never overwritten")
            return 2
    text = gate_text(a.copy)
    p = A1.toy_params()
    db, cpu_jobs = run_all(p, a.procs)
    res = {"gate": "G2.15(a3)", "toy_params": p, "gamma_per_km": GAMMA,
           "tests": {}, "cpu_s_jobs": cpu_jobs}
    ok = {}
    for h in H3:
        q = {"3": test3(db, h), "5": test5(db, h), "7": test7(db, h),
             "1": test1(db, h), "2": test2(db, h)}
        res["tests"][f"{h:g}"] = q
        ok[f"3_{h:g}"] = q["3"]["ok"]
        if h in HS:
            ok[f"1_{h:g}"], ok[f"2_{h:g}"] = q["1"]["ok"], q["2"]["ok"]
    r4, r6, r8 = test4(db), A2.test6(), test8()
    res["tests"]["4"], res["tests"]["6"], res["tests"]["8"] = r4, r6, r8
    ok["4"], ok["6"], ok["7_30"], ok["8"] = (r4["ok"], r6["ok"],
                                              res["tests"]["30"]["7"]["ok"], r8["ok"])
    res["ok"] = ok
    res["verdict"] = "PASS" if all(ok.values()) else "FAIL"
    res["command"] = " ".join([os.path.basename(sys.executable)] + sys.argv)
    res["sha256"] = {"script": A1.sha256(os.path.abspath(__file__)),
                     "toy_form": A1.sha256(os.path.abspath(TF.__file__)),
                     "toy": A1.sha256(os.path.abspath(T.__file__)),
                     "flat_toy": A1.sha256(os.path.abspath(FT.__file__))}
    L = ["# G2.15(a3): the corrected form of the term of stage 2 (code gate)", "",
         "The text as registered (copy `stageA/GATES_STAGE_A_2j.md`):", "", text, "",
         f"## Result: **{res['verdict']}**", "",
         f"Toy: {json.dumps(p)}; D = 1 + {GAMMA} a; 360 directions; steps and "
         "readings as in the script's docstring and `PLAN_Y1.md`.", ""]
    for h in H3:
        q = res["tests"][f"{h:g}"]
        r1, r2, r3, r5, r7 = q["1"], q["2"], q["3"], q["5"], q["7"]
        lim = "" if h in HS else " (reported, no limit)"
        L += [f"### Node {h:g} km", "", f"Test 1{lim} (cut {r1['n_cut']} at 64 R_E):"]
        for xn in ("e1", "car"):
            for rw in r1["a"][xn]:
                L.append(f"- (a) {xn}, R = {rw['R_over_RE']} R_E, |S ∩ G| = "
                         f"{rw['n_S']}: " + (
                             f"ratio {rw['ratio']:.3f} (1.7–2.3) {ok_s(rw['ok'])}; by "
                             f"direction {rw['by_dir_min']:.3f} to "
                             f"{rw['by_dir_max']:.3f}" if rw["n_S"] else "empty"))
            b = r1["b"][xn]
            L.append(f"- (b) {xn}, |S(32) ∩ G| = {b['n_S32']}: {b['lhs']:.3e} against "
                     f"{b['rhs']:.3e}: {ok_s(b['ok'])}")
        for tag, v in r1["reported"].items():
            L.append(f"- reported {tag}: ratios " + ", ".join(
                f"{rw['ratio']:.3f}" if rw["n_S"] else "–" for rw in v["a"])
                + f"; (b) {v['b']['lhs']:.2e} vs {v['b']['rhs']:.2e}")
        L.append(f"- readable: {r1['readable']} (largest number of empty radii "
                 f"{r1['radii_with_empty_set_max']})")
        L += ["", f"Test 2{lim}:"]
        for dec, rows in r2["by_dec"].items():
            for rw in rows:
                L.append(f"- {float(dec):g} km, {rw['n_dir']} dirs: " + ", ".join(
                    f"T({v}) {rw['T_' + v]:.2e}" for v in V)
                    + f"; T(B) down {rw['T_B_down']:.2e}; |A − Fd|/W "
                    f"{rw['A_minus_Fd']:.2e}; up |e1 − B|/W {rw['up_e1_minus_B']}")
        L.append(f"- (a) {ok_s(r2['ok_a'])}; (b) T(B) on the descending directions "
                 f"≤ 1e-8 at every step: {ok_s(r2['ok_b'])}; (c) T(A0) ≥ 10 T(A) at "
                 f"150 km: {ok_s(r2['ok_c'])}")
        f, c = r3["fine"], r3["coarse"]
        L += ["", f"Test 3 (cut {r3['n_cut']}, cut ∩ G {r3['n_cutG']}, Λ in cut "
              f"{r3['n_lam_in_cut']}, Λ in cut ∩ G {r3['n_lam_in_cutG']}):",
              f"- (a) M(B; cut ∩ G) {pct(f['B|cutG'])} (fine) / {pct(c['B|cutG'])} "
              f"(coarse): {ok_s(r3['ok_a'])}",
              f"- (b) M(B; cut) {pct(f['B|cut'])} / {pct(c['B|cut'])}: "
              f"{ok_s(r3['ok_b'])}"]
        for v in ("A", "A0", "F", "Fd"):
            L.append(f"- reported {v}: cut ∩ G {pct(f[v + '|cutG'])}, cut without G "
                     f"{pct(f[v + '|cut_noG'])}, cut {pct(f[v + '|cut'])} (fine); "
                     f"coarse {pct(c[v + '|cutG'])}, {pct(c[v + '|cut_noG'])}, "
                     f"{pct(c[v + '|cut'])}")
        L.append(f"- where (fine): {json.dumps(f['where'])}")
        for dec, d in r3["decay_reported"].items():
            L.append(f"- decay {float(dec):g} km: " + ", ".join(
                f"{k} {pct(x)}" for k, x in d.items()))
        L += ["", "Test 5 (no limit): " + "; ".join(
            f"{k}: " + (", ".join(f"{x:.2e}" for x in v["value"]) + " ratios "
                        + ", ".join(f"{x:.2f}" for x in v["ratios"])
                        + (" read" if v["read"] else " not read"))
            for k, v in r5.items() if isinstance(v, dict)), ""]
        L += [f"Test 7{'' if h == 30.0 else ' (reported)'}: r(A) base "
              f"{pct(r7['base']['r_A'])} at {r7['base']['where_A']}, 2 R_E "
              f"{pct(r7['2R']['r_A'])}, λ_P 45 {pct(r7['lam45']['r_A'])}; ratios "
              f"{r7['ratio_2R']:.2f}, {r7['ratio_lam45']:.2f} (≥ 5): {ok_s(r7['ok'])}"
              f"; M(B; cut) {pct(r7['base']['M_B'])}, {pct(r7['2R']['M_B'])}, "
              f"{pct(r7['lam45']['M_B'])}", ""]
    L += ["### Test 4 (dz 0.05; Λ ∩ the cut at 150 km)", ""]
    for h in H3:
        row = r4[f"{h:g}"]
        L.append(f"- {h:g} km: {row['n_lam_in_cut']} of Λ in the cut "
                 f"({row['n_lam_in_cutG']} in G)")
        for dec, d in row["by_dec"].items():
            L.append(f"  - {float(dec):g} km: " + ", ".join(
                f"N({v}) {pct(d['N_' + v])}" for v in V) + "; on G: " + ", ".join(
                f"{v} {pct(d['N_' + v + '_G'])}" for v in ("A", "A0", "B"))
                + f"; |A0 − A|/|e1| {pct(d['A0_minus_A'])}")
        if h in HS:
            L.append(f"  - limits: (a) {ok_s(row['ok_a'])}, (b) {ok_s(row['ok_b'])}, "
                     f"(c) {ok_s(row['ok_c'])}")
    L += ["", f"### Test 6: toy {r6['worst']['toy']:.2e}, solver azimuth "
          f"{r6['worst']['solver_azimuth']:.2e} (1e-14): {ok_s(r6['ok'])}", "",
          f"### Test 8: E = {json.dumps(r8['E'])}; ratios {r8['ratio_1e-5']:.4f}, "
          f"{r8['ratio_5e-6']:.4f} (1.9–2.1); plane {r8['plane_rel']:.1e} (1e-12): "
          f"{ok_s(r8['ok'])}", "",
          "Pass items: " + ", ".join(f"{k} {ok_s(v)}" for k, v in ok.items()), "",
          f"Core-s of the configurations: {cpu_jobs:.0f}.", "", "Command:", "",
          f"    {res['command']}", "",
          "sha256: " + ", ".join(f"{k} {v}" for k, v in res["sha256"].items()), ""]
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1, default=float)
    with open(md, "x") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
