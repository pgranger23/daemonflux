"""Build of the ground tables of a further draw (stage B, phase 2; order of
``$N3/c2/solver/stageA/GATES_STAGE_A_1s.md``, plan ``stageB/PHASE_B2_PLAN.md``).

Draw 1 is the registered tables (``sky/``, ``sky_wide/``, seed 20261123), never
written here.  Draw k = 2, 3, 4 has the seed 20261200 + k and the directory
``$N3/c2/solver/sky_draws/d<k>/``; its tables are built by the very builder of the
registered tables (the export ``code_d7ede51/tools``, ``boundary.py build OUT --x X
--y Y --h-ref 0 --seed S --jobs 4``), with the same settings but the seed.  Nodes
that have a table in ``sky/`` are allowed (a draw has its own tables everywhere).

- Lanes of 4 cores inside the cores 0-19 (``--lanes``, default 5); longest first
  (``build_sky_wide.est_min``); every table under ``taskset`` and
  ``/usr/bin/time -v``.
- Guard: a table starts only if the core-h of every time file of ``d<k>/logs/``
  (failed attempts included) plus the estimates of the running tables plus its own
  stay within ``--budget``.
- An existing table is skipped, never overwritten; an interrupted table resumes from
  its ``.work`` chunks; a restart goes on where the build stopped.
- A record per call, ``d<k>/build_<stamp>.json``, never overwritten.  At the end
  every table of the directory must carry the draw's seed (exit 3 if not).
- ``--control``: the registered table x -25, y -15 built again with the registered
  seed into ``sky_draws/control/`` and compared with ``sky_wide/``, bit for bit but
  the timings; ``control.json``; exit 1 if not equal.

Exit codes: 0 done; 1 a table failed or the budget stopped the call (or the control
differs); 2 refused; 3 a table of the directory carries another seed.

Usage::

    $PY tools/cascade3d/gates/build_sky_draw.py --control
    $PY tools/cascade3d/gates/build_sky_draw.py NODES.txt --draw 2 --dry
    $PY tools/cascade3d/gates/build_sky_draw.py NODES.txt --draw 2 [--lanes 5]
        [--budget 30]
"""

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import build_sky_wide as W  # noqa: E402

N3 = W.N3
PY = W.PY
S = os.path.join(N3, "c2", "solver")
SKY = os.path.join(S, "sky")
SKY_WIDE = os.path.join(S, "sky_wide")
SKY15 = os.path.join(S, "sky15")
ROOT = os.path.join(S, "sky_draws")
SEED_REGISTERED = 20261123
DRAWS = (2, 3, 4)
LANES = W.LANES
CONTROL_NODE = (-25.0, -15.0)
TIMING_KEYS = ("cpu_s", "wall_s", "created")


def seed_of(k):
    """The seed of draw k (20261200 + k); draw 1 is the registered set."""
    if k not in DRAWS:
        raise SystemExit(f"draw {k}: only the draws {DRAWS} are built here (draw 1 "
                         "is the registered tables)")
    return 20261200 + k


def draw_dir(k, root=ROOT):
    return os.path.join(root, f"d{k}")


def check_out(path):
    """Refuse the registered directories as output (by real path)."""
    rp = os.path.realpath(path)
    for d in (SKY, SKY_WIDE, SKY15):
        rd = os.path.realpath(d)
        if rp == rd or rp.startswith(rd + os.sep):
            raise SystemExit(f"{path}: the registered tables are never an output")
    return path


def read_nodes(path):
    nodes = []
    for ln in open(path):
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            x, y = (float(v) for v in ln.split(","))
            nodes.append((x, y))
    if len(set(nodes)) != len(nodes):
        raise SystemExit("repeated node")
    if not nodes:
        raise SystemExit("no node")
    return nodes


def used_coreh(out):
    """core-h of every time file of ``out/logs`` (failed attempts included)."""
    t = 0.0
    for p in glob.glob(os.path.join(out, "logs", "*.time*")):
        try:
            t += W.time_v(p)
        except (AttributeError, ValueError):
            pass                       # a time file of a process still running
    return t


def seeds_of_dir(out):
    """{table: seed} of every table of the directory."""
    res = {}
    for p in sorted(glob.glob(os.path.join(out, "sky_h0_*.npz"))):
        with np.load(p) as f:
            res[os.path.basename(p)] = int(f["seed"])
    return res


def build_cmd(code, out, n, seed, cores, tfile):
    return ["taskset", "-c", cores, "/usr/bin/time", "-v", "-o", tfile, PY,
            os.path.join(code, "tools", "cascade3d", "boundary.py"), "build", out,
            "--x", f"{n[0]:g}", "--y", f"{n[1]:g}", "--h-ref", "0", "--seed",
            str(seed), "--jobs", "4"]


def code_env(code):
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join([os.path.join(code, "tools", s) for s in
                                  ("cascade3d", "mc3d", "mceq3d")]
                                 + [env.get("PYTHONPATH", "")])
    return env


def run_one(code, out, n, seed, cores):
    """One table under taskset and time -v; logs of a failed attempt kept."""
    t = W.tag(*n)
    logs = os.path.join(out, "logs")
    os.makedirs(logs, exist_ok=True)
    tfile, lfile = (os.path.join(logs, t + s) for s in (".time", ".log"))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for p in (tfile, lfile):
        if os.path.exists(p):
            os.rename(p, f"{p}.{stamp}")
    with open(lfile, "w") as fh:
        return subprocess.call(build_cmd(code, out, n, seed, cores, tfile),
                               stdout=fh, stderr=subprocess.STDOUT,
                               env=code_env(code))


def cmd_control(a):
    out = check_out(os.path.join(a.root, "control"))
    js = os.path.join(out, "control.json")
    if os.path.exists(js):
        print(f"{js} exists; never overwritten")
        return 2
    ref = W.table_path(SKY_WIDE, *CONTROL_NODE)
    new = W.table_path(out, *CONTROL_NODE)
    c0 = time.time()
    rc = 0
    if not os.path.exists(new):
        rc = run_one(a.code, out, CONTROL_NODE, SEED_REGISTERED, a.cores)
    if rc != 0 or not os.path.exists(new):
        print(f"control build failed (exit {rc})")
        return 1
    with np.load(ref) as f:
        r = {k: f[k] for k in f.files}
    with np.load(new) as f:
        n = {k: f[k] for k in f.files}
    diff = sorted(k for k in set(r) | set(n) if k not in TIMING_KEYS
                  and (k not in r or k not in n or not np.array_equal(r[k], n[k])))
    rec = {"node": CONTROL_NODE, "seed": SEED_REGISTERED, "registered": ref,
           "registered_sha256": W.sha256(ref), "rebuilt": new,
           "rebuilt_sha256": W.sha256(new),
           "keys_compared": sorted(k for k in r if k not in TIMING_KEYS),
           "keys_differing": diff, "equal": not diff,
           "code": a.code, "module_sha256": W.code_record(a.code),
           "core_h": used_coreh(out), "wall_s": time.time() - c0,
           "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(js, "x") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec[k] for k in ("equal", "keys_differing", "core_h")}))
    return 0 if not diff else 1


def cmd_build(a):
    if a.nodes is None or a.draw is None:
        raise SystemExit("NODES.txt and --draw are required")
    seed = seed_of(a.draw)
    if a.seed is not None and a.seed != seed:
        raise SystemExit(f"--seed {a.seed}: draw {a.draw} has the seed {seed}")
    if not 1 <= a.lanes <= len(LANES):
        raise SystemExit(f"1 to {len(LANES)} lanes (cores 0-19)")
    out = check_out(draw_dir(a.draw, a.root))
    nodes = read_nodes(a.nodes)
    nodes.sort(key=lambda n: -W.est_min(n[1]))
    est = {n: W.est_min(n[1]) / 60.0 for n in nodes}
    have = [n for n in nodes if os.path.exists(W.table_path(out, *n))]
    todo = [n for n in nodes if n not in have]
    used0 = used_coreh(out)
    print(f"draw {a.draw}, seed {seed}, into {out}: {len(nodes)} tables, {len(have)} "
          f"already there, {len(todo)} to build, estimated "
          f"{sum(est[n] for n in todo):.2f} core-h; used so far {used0:.2f}; lanes "
          f"{LANES[:a.lanes]}; budget {a.budget} core-h", flush=True)
    if a.dry:
        for n in nodes:
            print(f"  {W.tag(*n)}  est {60 * est[n]:.1f} core-min"
                  + ("  [there]" if n in have else ""))
        return 0
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rec_path = os.path.join(out, f"build_{stamp}.json")
    if os.path.exists(rec_path):
        raise SystemExit(f"{rec_path} exists")
    lock = threading.Lock()
    queue = list(todo)
    running = {}
    done, stopped, failed = [], [], []

    def lane(cores):
        while True:
            with lock:
                if not queue:
                    return
                n = queue[0]
                if os.path.exists(W.table_path(out, *n)):
                    queue.pop(0)
                    continue
                if (used_coreh(out) + sum(est[m] for m in running.values())
                        + est[n] > a.budget):
                    stopped.extend(queue)
                    queue.clear()
                    return
                queue.pop(0)
                running[cores] = n
            rc = run_one(a.code, out, n, seed, cores)
            with lock:
                running.pop(cores)
                (done if rc == 0 else failed).append(n)
                print(f"{time.strftime('%H:%M:%S')} {W.tag(*n)} lane {cores} exit "
                      f"{rc}; used {used_coreh(out):.2f} core-h", flush=True)

    th = [threading.Thread(target=lane, args=(c,)) for c in LANES[:a.lanes]]
    for x in th:
        x.start()
    for x in th:
        x.join()
    seeds = seeds_of_dir(out)
    bad = {k: v for k, v in seeds.items() if v != seed}
    missing = [n for n in nodes if not os.path.exists(W.table_path(out, *n))]
    rec = {"draw": a.draw, "seed": seed, "out": out, "nodes_file":
           os.path.abspath(a.nodes), "nodes_sha256": W.sha256(a.nodes),
           "nodes": nodes, "code": a.code, "module_sha256": W.code_record(a.code),
           "done": done, "skipped_there": have, "failed": failed,
           "not_built_budget": stopped, "missing_at_end": missing,
           "core_h_call": used_coreh(out) - used0, "core_h_dir": used_coreh(out),
           "budget": a.budget, "lanes": LANES[:a.lanes],
           "tables_in_dir": len(seeds), "tables_other_seed": bad,
           "started": stamp, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(rec_path, "x") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec[k] for k in ("core_h_call", "failed",
                                          "not_built_budget", "tables_other_seed")}))
    if bad:
        return 3
    return 0 if not failed and not stopped and not missing else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("nodes", nargs="?")
    ap.add_argument("--draw", type=int)
    ap.add_argument("--seed", type=int, help="optional; must be the draw's seed")
    ap.add_argument("--lanes", type=int, default=5)
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--cores", default="0-3", help="cores of the control table")
    ap.add_argument("--root", default=ROOT, help="sky_draws (tests only)")
    ap.add_argument("--code", default=W.CODE,
                    help="exported code holding tools/ (default: the builder of "
                    "the registered tables)")
    a = ap.parse_args(argv)
    try:
        return cmd_control(a) if a.control else cmd_build(a)
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
