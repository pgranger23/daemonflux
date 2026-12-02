"""G2.11f: the share of the draw in the residual (stage B, phase 2; no solve; a
measurement with a rule).

Binding text: the G2.11f block of ``$N3/c2/solver/stageA/GATES_STAGE_A_1s.md``
(quoted verbatim; the script refuses to run without it).  Plan:
``stageB/PHASE_B2_PLAN.md`` section 5.

- Basis: the registered one, ``stageB/b3/basis.npz`` (draw 1); P_n as in G2.11e.
- Tables: draw 2 from ``<root>/d2/``; only the tables of ``stageB/b4/nodes_first.txt``
  are needed; each must be there and carry the seed 20261202 (else exit 2).
- For every held-out member X and k = 1, 2: x_k = v_0 + m_k(X) - m_k(0, 0), m_k from
  the tables of draw k alone, both through the same code (``family_b.forb_stack``
  with the draw, ``family_b.member``); r_k = x_k - P_n x_k; n = 26 and 51.
- Controls: (registered) the rms of r_1 of the members A and B of G2.11e against
  ``gates/G2.11e/G2.11e.json``, relative 5e-4 (exit 5); (added, changes neither the
  measure nor the rule) draw 1 built afresh against the stored draw-1 vectors
  (``held_vectors`` and f00 of the basis file): largest absolute difference at most
  1e-10 (exit 4).
- τ = (r_1 . r_2) / (r_1 . r_1) per member and pooled (sums over the members).
- The rule, read at n = 51: pooled τ <= 0.5 and τ of member A <= 0.64: go (exit
  0); otherwise no go (exit 10).
- One result file ``gates/G2.11f/G2.11f.md`` + ``.json``, never overwritten
  (exit 2).  ``--dry`` checks the inputs and writes nothing.

Memory: the two stacks of forbidden shares (about 0.1 GB each) and the 228 x 53 550
vectors per draw (0.1 GB each); peak below 2 GB.  Cost: 2 x 229 members at about
1.1 core-s, divided over ``--jobs`` forked workers (the cores are set by taskset).

Usage::

    taskset -c 20-23 $PY tools/cascade3d/gates/g2_11f.py --dry
    taskset -c 20-23 $PY tools/cascade3d/gates/g2_11f.py --jobs 4
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
COPY = os.path.join(S, "stageA", "GATES_STAGE_A_1s.md")
BASIS = os.path.join(S, "stageB", "b3", "basis.npz")
NODES = os.path.join(S, "stageB", "b4", "nodes_first.txt")
G211E = os.path.join(S, "gates", "G2.11e", "G2.11e.json")
ROOT = os.path.join(S, "sky_draws")
OUTDIR = os.path.join(S, "gates", "G2.11f")
SEED_D2 = 20261202
NS = (26, 51)
TAU_POOL = 0.5
TAU_A = 0.64
TOL_REG = 5e-4
TOL_FRESH = 1e-10
QUANT = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def gate_text(path=COPY):
    s = open(path).read()
    i = s.index("**G2.11f. The share of the draw in the residual")
    j = s.index("**What follows a go, fixed now.**", i)
    t = s[i:j].rstrip()
    if "Pooled τ at most 0.5" not in t or "at most 0.64" not in t:
        raise SystemExit("the rule is not in the quoted text")
    return t


def read_nodes(path):
    out = []
    for ln in open(path):
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            out.append(tuple(float(v) for v in ln.split(",")))
    return out


def check_tables(nodes, d2, seed):
    """Every node has its table in d2 with the seed; returns the list of problems."""
    import boundary as B

    bad = []
    for x, y in nodes:
        p = B.table_path(d2, (x, y), 0.0)
        if not os.path.exists(p):
            bad.append(f"missing {os.path.basename(p)}")
            continue
        with np.load(p) as f:
            s = int(f["seed"])
        if s != seed:
            bad.append(f"{os.path.basename(p)} has seed {s}")
    return bad


def rule(tau_pool, tau_a):
    """Go if pooled τ <= 0.5 and τ of member A <= 0.64 (unrounded)."""
    return bool(tau_pool <= TAU_POOL and tau_a <= TAU_A)


def measure(X1, X2, basis, n):
    """Per member and pooled quantities of r_k = x_k - P_n x_k."""
    def resid(X):
        return X - (X @ basis[:n].T) @ basis[:n]

    R1, R2 = resid(X1), resid(X2)
    d11 = np.einsum("ij,ij->i", R1, R1)
    d12 = np.einsum("ij,ij->i", R1, R2)
    d22 = np.einsum("ij,ij->i", R2, R2)
    M = 0.5 * (R1 + R2)
    D = X2 - X1
    return {"tau": d12 / d11, "tau_pooled": float(d12.sum() / d11.sum()),
            "rms_r1": np.sqrt(np.mean(R1 ** 2, axis=1)),
            "rms_r2": np.sqrt(np.mean(R2 ** 2, axis=1)),
            "cos": d12 / np.sqrt(d11 * d22),
            "rms_mean": np.sqrt(np.mean(M ** 2, axis=1)),
            "rms_x2_x1": np.sqrt(np.mean(D ** 2, axis=1)),
            "max_r1": np.abs(R1).max(axis=1), "max_r2": np.abs(R2).max(axis=1),
            "max_mean": np.abs(M).max(axis=1)}


_POOL = {}


def _member(m):
    import family_b as FB

    try:
        return FB.member(m, _POOL["Fst"], _POOL["grid"], _POOL["nodes"])
    except SystemExit as e:                 # never let a worker exit silently
        raise RuntimeError(str(e)) from None


def members_of_draw(draw, root, ms, jobs):
    """Forbidden shares of the members ``ms`` on the tables of one draw."""
    import boundary as B
    import family_b as FB

    grid = FB.grid_a()
    Fst, _p = FB.forb_stack(grid, draw=draw, root=root)
    _POOL.update(Fst=Fst, grid=grid, nodes=B.line_nodes())
    if jobs <= 1:
        out = [_member(m) for m in ms]
    else:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(jobs) as pool:
            out = pool.map(_member, ms, chunksize=1)
    _POOL.clear()
    return np.stack(out)


def cmd(a):
    md, js = (os.path.join(a.outdir, "G2.11f" + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            print(f"{p} exists; the result file is written once")
            return 2
    for p in (a.copy, a.basis, a.nodes, a.g211e):
        if not os.path.exists(p):
            print(f"missing input {p}")
            return 2
    text = gate_text(a.copy)
    d2 = os.path.join(a.root, "d2")
    nodes = read_nodes(a.nodes)
    bad = check_tables(nodes, d2, SEED_D2)
    if bad:
        print(f"draw 2 is not ready in {d2}: {len(bad)} of {len(nodes)} tables: "
              + "; ".join(bad[:10]) + (" ..." if len(bad) > 10 else ""))
        return 2
    bz = np.load(a.basis)
    ho = [tuple(m) for m in json.loads(str(bz["members_held"]))]
    e = json.load(open(a.g211e))
    ia, ib = int(e["members"]["A"]["index"]), int(e["members"]["B"]["index"])
    if list(ho[ia]) != e["members"]["A"]["member"] or \
            list(ho[ib]) != e["members"]["B"]["member"]:
        raise SystemExit("the members A and B are not those of the basis")
    sel = list(range(len(ho))) if a.members is None else \
        [int(v) for v in a.members.split(",")]
    if ia not in sel or ib not in sel:
        raise SystemExit("the members A and B must be in the selection")
    recs = sorted(glob.glob(os.path.join(d2, "build_*.json")))
    print(f"inputs ok: {len(nodes)} tables of draw 2 with seed {SEED_D2}; "
          f"{len(sel)} held-out members; build records {len(recs)}", flush=True)
    if a.dry:
        print("dry run: nothing computed, nothing written")
        return 0
    import family_b as FB
    import g2_7

    t0, c0 = time.time(), os.times()
    _ry, ks, ks_sha = g2_7.build_geometry()
    if ks_sha != str(bz["ks_sha256"]):
        raise SystemExit("the kernel set is not that of the basis")
    W1, b0 = FB.level1_weights(ks)
    basis = bz["basis"]
    v0 = FB.vec(bz["f0"], W1, b0)
    ms = [ho[i] for i in sel] + [FB.M00]
    X = {}
    fresh = {}
    for k in (1, 2):
        F = members_of_draw(k, a.root, ms, a.jobs)
        V = np.stack([FB.vec(f, W1, b0) for f in F])
        X[k] = v0[None] + (V[:-1] - V[-1][None])
        fresh[k] = V
    # control (added): draw 1 afresh against the stored draw-1 vectors
    Y1 = bz["held_vectors"][sel]
    x00 = FB.vec(bz["f00"], W1, b0)
    dfresh = max(float(np.abs(fresh[1][:-1] - Y1).max()),
                 float(np.abs(fresh[1][-1] - x00).max()))
    res = {"gate": "G2.11f", "n_members": len(sel), "selection":
           None if a.members is None else sel,
           "control_fresh_draw1_max_abs": dfresh, "ranks": {}}
    if dfresh > TOL_FRESH:
        print(f"control: draw 1 afresh differs from the stored vectors by {dfresh}")
        return 4
    pos = {i: q for q, i in enumerate(sel)}
    qa, qb = pos[ia], pos[ib]
    ctrl = {}
    for n in NS:
        m = measure(X[1], X[2], basis, n)
        for lab, q in (("A", qa), ("B", qb)):
            want = float(e["ranks"][str(n)][lab]["rms_entry"])
            got = float(m["rms_r1"][q])
            ctrl[f"{lab}_n{n}"] = {"rms_r1": got, "G2.11e": want,
                                   "rel": abs(got - want) / want}
        tau = m["tau"]
        res["ranks"][str(n)] = {
            "tau_pooled": m["tau_pooled"],
            "tau_quantiles": dict(zip([str(v) for v in QUANT],
                                      np.quantile(tau, QUANT).tolist())),
            "tau_max_member": list(ms[int(np.argmax(tau))]),
            "tau_min_member": list(ms[int(np.argmin(tau))]),
            "A": {k: float(v[qa]) for k, v in m.items() if k != "tau_pooled"},
            "B": {k: float(v[qb]) for k, v in m.items() if k != "tau_pooled"},
            "per_member": {k: np.asarray(v).tolist() for k, v in m.items()
                           if k != "tau_pooled"},
            "pooled_rms_r1": float(np.sqrt(np.mean(m["rms_r1"] ** 2))),
            "pooled_rms_r2": float(np.sqrt(np.mean(m["rms_r2"] ** 2))),
            "pooled_rms_mean": float(np.sqrt(np.mean(m["rms_mean"] ** 2))),
            "pooled_rms_x2_x1": float(np.sqrt(np.mean(m["rms_x2_x1"] ** 2)))}
    res["control_registered"] = ctrl
    if max(c["rel"] for c in ctrl.values()) > TOL_REG:
        os.makedirs(a.outdir, exist_ok=True)
        with open(os.path.join(a.outdir, "control_failed.json"), "x") as fh:
            json.dump(res, fh, indent=1)
        print("control: the rms of r_1 of A or B is not that of G2.11e")
        return 5
    r51 = res["ranks"]["51"]
    go = rule(r51["tau_pooled"], r51["A"]["tau"])
    code = 0 if go else 10
    res.update({
        "rule": {"tau_pooled_n51": r51["tau_pooled"], "tau_A_n51": r51["A"]["tau"],
                 "limits": [TAU_POOL, TAU_A], "go": go},
        "exit_code": code,
        "verdict": "GO: the floor is mostly the draw; the rest of draw 2 and the "
                   "draws 3 and 4 are built" if go else
                   "NO GO: no further table is built; the manager weighs the other "
                   "ways and writes the choice before any run; the PI is told",
        "members_A_B": {"A": e["members"]["A"]["member"],
                        "B": e["members"]["B"]["member"]},
        "sha256": {"script": sha256(os.path.abspath(__file__)),
                   "basis": sha256(a.basis), "nodes_first": sha256(a.nodes),
                   "G2.11e.json": sha256(a.g211e),
                   "build_records_d2": {os.path.basename(p): sha256(p)
                                        for p in recs}},
        "seed_d2": SEED_D2, "root": a.root, "ks_sha256": ks_sha,
        "command": " ".join(sys.argv),
        "cost": {"wall_s": time.time() - t0,
                 "cpu_s_main": sum(os.times()[:2]) - sum(c0[:2]),
                 "cpu_s_children": sum(os.times()[2:4]) - sum(c0[2:4])},
        "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    L = ["# G2.11f: the share of the draw in the residual", "", "## The text "
         "(copy `stageA/GATES_STAGE_A_1s.md`)", "", text, "",
         f"## Verdict: **{res['verdict']}**", "",
         f"Rule at n = 51: pooled τ = {r51['tau_pooled']:.4f} (limit {TAU_POOL}), "
         f"τ of member A = {r51['A']['tau']:.4f} (limit {TAU_A}); exit {code}.", "",
         f"Members: {len(sel)} held out. Control (registered): the rms of r_1 of A "
         "and B against G2.11e, relative "
         + ", ".join(f"{k} {v['rel']:.1e}" for k, v in ctrl.items())
         + f" (limit {TOL_REG}). Control (added): draw 1 afresh against the stored "
         f"vectors, largest absolute difference {dfresh:.1e} (limit {TOL_FRESH}).",
         ""]
    for n in NS:
        r = res["ranks"][str(n)]
        q = r["tau_quantiles"]
        L += [f"### n = {n}", "",
              f"- pooled τ {r['tau_pooled']:.4f}; τ over the members: min "
              f"{q['0.0']:.3f}, 5% {q['0.05']:.3f}, 25% {q['0.25']:.3f}, median "
              f"{q['0.5']:.3f}, 75% {q['0.75']:.3f}, 95% {q['0.95']:.3f}, max "
              f"{q['1.0']:.3f} (largest {tuple(r['tau_max_member'])}, smallest "
              f"{tuple(r['tau_min_member'])})",
              f"- pooled rms: r_1 {r['pooled_rms_r1']:.3e}, r_2 "
              f"{r['pooled_rms_r2']:.3e}, (r_1 + r_2)/2 {r['pooled_rms_mean']:.3e}, "
              f"x_2 - x_1 {r['pooled_rms_x2_x1']:.3e}", "",
              "| member | τ | rms r_1 | rms r_2 | cos | rms (r_1+r_2)/2 | rms x_2 - x_1"
              " | max r_1 | max r_2 | max mean |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for lab in ("A", "B"):
            v = r[lab]
            L.append(f"| {lab} {tuple(e['members'][lab]['member'])} | {v['tau']:.4f}"
                     f" | {v['rms_r1']:.3e} | {v['rms_r2']:.3e} | {v['cos']:.3f} | "
                     f"{v['rms_mean']:.3e} | {v['rms_x2_x1']:.3e} | {v['max_r1']:.2e}"
                     f" | {v['max_r2']:.2e} | {v['max_mean']:.2e} |")
        L.append("")
    L += ["The full table per member is in the json.", "", "Command:", "",
          f"    {res['command']}", "", "sha256:", ""] + [
        f"- {k}: {v}" for k, v in res["sha256"].items()
        if k != "build_records_d2"] + [
        f"- build record {k}: {v}" for k, v in
        res["sha256"]["build_records_d2"].items()] + [""]
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1)
    with open(md, "x") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return code


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--basis", default=BASIS)
    ap.add_argument("--nodes", default=NODES)
    ap.add_argument("--g211e", default=G211E)
    ap.add_argument("--copy", default=COPY)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--members", default=None,
                    help="tests only: indices of held-out members (A, B included)")
    a = ap.parse_args(argv)
    return cmd(a)


if __name__ == "__main__":
    sys.exit(main())
