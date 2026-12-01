"""Build of the wide ground tables (stage A; ``$N3/c2/solver/stageA/TABLES_PLAN.md``).

Writes ONLY into ``$N3/c2/solver/sky_wide/`` (tables, ``logs/``, ``code_<sha>/``,
``build.json``).  Table settings: those of ``sky/`` (``boundary.py build OUT --x X
--y Y --h-ref 0 --seed 20261123 --jobs 4``, the default line nodes, 36 sectors and
rung ladder of ``boundary.SkyTable``), run with the very builder of the grid-B
tables of ``sky/``: the exported copy ``$N3/c2/solver/code_d7ede51/tools``
(``sky/build_gridB.sh``; read only), so that the build depends neither on the
working tree nor on git.

- The node list (``x,y`` per line, degrees) is the plan's; nodes already in
  ``sky/`` are refused (no existing table is rebuilt), and a table already in
  ``sky_wide/`` is skipped (``SkyTable.build`` never overwrites).
- Lanes of 4 cores inside cores 0-19 (``--lanes``, default 4: 0-3, 4-7, 8-11,
  12-15); the tables are dealt longest first (estimated cost) to the lane that
  frees first.  Each table runs under ``taskset`` and ``/usr/bin/time -v``.
- Budget guard: a table starts only if the core-h already used (``time -v`` user +
  system of the finished tables of this directory) plus the estimates of the tables
  running plus its own estimate stay within ``--budget`` (18 core-h); otherwise
  the lane stops and the run ends with the list of tables not built.
- Memory: about 0.1 GB per table.

Usage::

    $PY tools/cascade3d/gates/build_sky_wide.py NODES.txt --dry
    $PY tools/cascade3d/gates/build_sky_wide.py NODES.txt [--lanes 4] [--budget 18]
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
R = os.environ.get("R", "/afs/cern.ch/work/p/pigrange/daemonflux")
PY = os.environ.get("PY", sys.executable)
SKY = os.path.join(N3, "c2", "solver", "sky")
OUT = os.path.join(N3, "c2", "solver", "sky_wide")
SEED = 20261123
LANES = ("0-3", "4-7", "8-11", "12-15", "16-19")


def est_min(y):
    """Estimated cost of a ground table in row y [core-min] (TABLES_PLAN.md): the
    measured row means of sky/ and sky15/ (x 1.03 for h = 0) for |y| <= 15, the
    probes of 2026-12-01 beyond (y 20: 19.2, y 25: 14.2, flat beyond), the south
    flat at 1.34."""
    pts = ((-15.0, 1.34), (-12.5, 1.45), (-10.0, 1.57), (-7.5, 1.79), (-5.0, 2.12),
           (-2.5, 3.38), (0.0, 4.84), (2.5, 5.71), (5.0, 6.88), (7.5, 9.28),
           (10.0, 13.65), (12.5, 16.2), (15.0, 19.4), (20.0, 19.2), (25.0, 14.2))
    if y <= pts[0][0]:
        return pts[0][1]
    if y >= pts[-1][0]:
        return pts[-1][1]
    for (y0, c0), (y1, c1) in zip(pts[:-1], pts[1:]):
        if y0 <= y <= y1:
            return c0 + (c1 - c0) * (y - y0) / (y1 - y0)
    raise ValueError(y)


def tag(x, y):
    return f"x{x:g}_y{y:g}"


def table_path(d, x, y):
    return os.path.join(d, f"sky_h0_x{x:+05.1f}_y{y:+05.1f}.npz")


def time_v(path):
    s = open(path).read()
    u = float(re.search(r"User time \(seconds\): ([\d.]+)", s).group(1))
    t = float(re.search(r"System time \(seconds\): ([\d.]+)", s).group(1))
    return (u + t) / 3600.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


CODE = os.path.join(N3, "c2", "solver", "code_d7ede51")


def code_record(code):
    """sha256 of the builder's modules (the copy is never written)."""
    mods = {}
    for sub in ("cascade3d/boundary.py", "mc3d/cutoff.py", "mc3d/primaries.py"):
        mods[sub] = sha256(os.path.join(code, "tools", sub))
    return mods


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("nodes")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--budget", type=float, default=18.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--code", default=CODE,
                    help="exported code copy holding tools/ (default: the builder "
                    "of sky/ grid B)")
    a = ap.parse_args(argv)
    if not 1 <= a.lanes <= len(LANES):
        raise SystemExit("1 to 5 lanes (cores 0-19)")
    if os.path.abspath(a.out) in (os.path.abspath(SKY),
                                  os.path.join(N3, "c2", "solver", "sky15")):
        raise SystemExit("never into sky/ or sky15/")
    nodes = []
    for ln in open(a.nodes):
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            x, y = (float(v) for v in ln.split(","))
            nodes.append((x, y))
    if len(set(nodes)) != len(nodes):
        raise SystemExit("repeated node")
    old = [n for n in nodes if os.path.exists(table_path(SKY, *n))]
    if old:
        raise SystemExit(f"nodes already in sky/: {old}")
    nodes.sort(key=lambda n: -est_min(n[1]))
    est = {n: est_min(n[1]) / 60.0 for n in nodes}
    total = sum(est.values())
    print(f"{len(nodes)} tables, estimated {total:.1f} core-h; lanes "
          f"{LANES[:a.lanes]}; budget {a.budget} core-h", flush=True)
    if a.dry:
        for n in nodes:
            print(f"  {tag(*n)}  est {60 * est[n]:.1f} core-min")
        return 0
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    code = a.code
    mods = code_record(code)
    head = os.path.basename(code)
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join([os.path.join(code, "tools", s) for s in
                                  ("cascade3d", "mc3d", "mceq3d")]
                                 + [env.get("PYTHONPATH", "")])
    lock = threading.Lock()
    queue = list(nodes)
    running = {}
    done, stopped, failed = [], [], []

    def used():
        return sum(time_v(os.path.join(a.out, "logs", tag(*n) + ".time"))
                   for n in done)

    def lane(cores):
        while True:
            with lock:
                if not queue:
                    return
                n = queue[0]
                if os.path.exists(table_path(a.out, *n)):
                    queue.pop(0)
                    continue
                if used() + sum(est[m] for m in running.values()) + est[n] > a.budget:
                    stopped.extend(queue)
                    queue.clear()
                    return
                queue.pop(0)
                running[cores] = n
            t = tag(*n)
            cmd = ["taskset", "-c", cores, "/usr/bin/time", "-v", "-o",
                   os.path.join(a.out, "logs", t + ".time"), PY,
                   os.path.join(code, "tools", "cascade3d", "boundary.py"), "build",
                   a.out, "--x", f"{n[0]:g}", "--y", f"{n[1]:g}", "--h-ref", "0",
                   "--seed", str(SEED), "--jobs", "4"]
            with open(os.path.join(a.out, "logs", t + ".log"), "w") as fh:
                rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                     env=env)
            with lock:
                running.pop(cores)
                (done if rc == 0 else failed).append(n)
                print(f"{time.strftime('%H:%M:%S')} {t} lane {cores} exit {rc}; used "
                      f"{used():.2f} core-h", flush=True)

    th = [threading.Thread(target=lane, args=(c,)) for c in LANES[:a.lanes]]
    for x in th:
        x.start()
    for x in th:
        x.join()
    rec = {"head": head, "code": code, "module_sha256": mods, "nodes": nodes,
           "done": done, "failed": failed, "not_built_budget": stopped,
           "core_h": used(), "budget": a.budget, "lanes": LANES[:a.lanes],
           "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    p = os.path.join(a.out, "build.json")
    if os.path.exists(p):
        p = os.path.join(a.out, f"build_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(p, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec[k] for k in ("core_h", "failed", "not_built_budget")}))
    return 0 if not failed and not stopped else 1


if __name__ == "__main__":
    sys.exit(main())
