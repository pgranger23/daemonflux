"""Cells of G2.4(b): cap averages shifted per ground direction (cascade3d C2).

``GATES.md``, entry of 2026-11-30, section 2, and ``DESIGN_C2.md`` 3.4.  At the
reference altitude h_ref = 15 km a ground direction (cos Z = c, arrival azimuth phi,
north through east) belongs to the location under its line's crossing of 15 km,
displaced from the ground point by the angle at the Earth's centre

    alpha(c) = Z - asin(sin Z * R / (R + h)),   Z = acos c,  R = 6371 km, h = 15 km

towards phi: ``d = alpha (sin phi, cos phi)`` in the map coordinates (x east, y north),
applied as the flat shift of ``LocationGrid.cap_weights``.  The deficit is linear in
the cap weights, so the cap average shifted by d is interpolated from n cap averages
at fixed shifts s_i (one boundary each, ``run_solve3d.py run --shift``):

    Phi(c, phi) = Phi_0(c) + sum_i w_i(d(c, phi)) dPhi_i(c, phi),

``dPhi_i(c, phi) = sum_m dI^c_m,i(c) cos(m phi) + dI^s_m,i(c) sin(m phi)`` the series of
solve i, and ``w_i(d)`` the interpolation weights of the stencil in a polynomial space
of dimension n that contains the constants (so ``sum_i w_i = 1`` and Phi_0 is not
touched).

Azimuth bins: the mean of Phi over each bin of 30 deg by Gauss-Legendre quadrature in
phi (``n_q`` nodes per bin; the integrand is a trigonometric polynomial of degree
M + 2 deg(space), so the rule converges spectrally; :func:`cells` reports the change
from ``n_q`` to ``2 n_q``).  Then ``assemble3d.azimuth_cells`` (PCHIP in cos Z over
the ground nodes, band means in the bin convention), exactly as
``run_solve3d.py combine``.  Each ground node mu0 of the solve uses its own alpha:
the row cos Z 0 to 0.1 is covered by the nodes 0, 0.0327, 0.05, 0.0654 and 0.1, the
horizontal node mu0 = 0 with alpha(0) = 3.93 deg.

Usage (after the n shifted solves; each directory holds ``tangents_b1..b4``)::

    $PY tools/cascade3d/gates/shift_cells.py OUT.npz \
        --solves DIR_00,DIR_0p4,DIR_0m4,DIR_p40,DIR_m40,DIR_44 --space quad

Rotation of the local frame (``--rotate``, off by default; GATES.md, addition of
2026-11-30 to the entry of G2.4(b)): the field of every shifted solve is read at the
azimuth phi + delta(c, phi) in place of phi, the weights w_i(d(c, phi)) and the
quadrature staying at phi.  delta is the bearing, at the displaced point, of the
great circle that leaves the site at the bearing phi and reaches that point after the
angle alpha(c), minus phi (:func:`frame_rotation_deg`, exact on the sphere, the site
of ``boundary.SITE``; to first order alpha tan(latitude) sin phi).  The integrand is
then no longer a trigonometric polynomial: the rule is doubled from ``n_q`` until the
change of the cells is below 1e-6 relative.  Off, the code path and the output are
those of the flat assembly (bit for bit).

The output has the keys of ``run_solve3d.py combine`` (``phi_cut``, ``phi_cut_M8``,
``phi_0``, the axes, ``species``, ``tags``) plus the shifts, the space, h, n_q and the
quadrature check.  It refuses to overwrite.
"""

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

R_EARTH_KM = 6371.0
H_REF_KM = 15.0
#: the six shifts of the gate text (deg; x east, y north)
SIX = ((0.0, 0.0), (4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0), (4.0, 4.0))
#: polynomial spaces by name: monomials (power of x, power of y)
SPACES = {
    "quad": ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)),
}
SCALE_DEG = 4.0  # monomials in (x / 4 deg, y / 4 deg): conditioning


def alpha_deg(cosz, h_km=H_REF_KM, r_km=R_EARTH_KM):
    """Angle at the Earth's centre between a ground point and its line's crossing of
    the altitude ``h_km``, for the ground zenith ``acos(cosz)`` [deg]."""
    z = np.arccos(np.clip(np.asarray(cosz, float), -1.0, 1.0))
    return np.degrees(z - np.arcsin(np.sin(z) * r_km / (r_km + h_km)))


def displacement(cosz, az_deg, h_km=H_REF_KM):
    """Flat displacement d = alpha (sin phi, cos phi) [deg], shape (..., 2)."""
    a = alpha_deg(cosz, h_km)
    p = np.radians(np.asarray(az_deg, float))
    a, p = np.broadcast_arrays(a, p)
    return np.stack([a * np.sin(p), a * np.cos(p)], -1)


def parse_space(text):
    """A named space (``SPACES``) or monomials "1,x,y,xx,yy,xy,yyy" -> tuple of
    (power of x, power of y)."""
    if text in SPACES:
        return SPACES[text]
    out = []
    for t in text.split(","):
        t = t.strip()
        out.append((0, 0) if t == "1" else (t.count("x"), t.count("y")))
    if len(set(out)) != len(out) or (0, 0) not in out:
        raise ValueError(f"space {text}: repeated monomial or no constant")
    return tuple(out)


def space_label(space):
    """ "1,x,y,xx,yy,xy" from monomials."""
    return ",".join("1" if (i, j) == (0, 0) else "x" * i + "y" * j for i, j in space)


def monomials(d, space, scale=SCALE_DEG):
    """Values (..., n) of the monomials of ``space`` at points ``d`` (..., 2)."""
    d = np.asarray(d, float) / scale
    return np.stack([d[..., 0] ** i * d[..., 1] ** j for i, j in space], -1)


def vandermonde(shifts, space, scale=SCALE_DEG):
    """V[i, j] = p_j(s_i) and its 2-norm condition number."""
    V = monomials(np.asarray(shifts, float), space, scale)
    if V.shape[0] != V.shape[1]:
        raise ValueError(
            f"{V.shape[0]} shifts for a space of dimension " f"{V.shape[1]}"
        )
    return V, float(np.linalg.cond(V))


def is_unisolvent(shifts, space, tol=1e12):
    """True if the stencil interpolates uniquely in ``space``: square Vandermonde
    matrix, full rank by SVD (smallest singular value > 1e-10 of the largest) and
    condition number below ``tol``."""
    try:
        V, cond = vandermonde(shifts, space)
    except ValueError:
        return False, np.inf
    sv = np.linalg.svd(V, compute_uv=False)
    return bool(sv[-1] > 1e-10 * sv[0] and cond < tol), cond


def interp_weights(shifts, space, d):
    """Weights w (..., n) with ``f(d) ~ sum_i w_i f(s_i)``, exact for ``space``."""
    V, _c = vandermonde(shifts, space)
    P = monomials(d, space)
    sh = P.shape
    w = np.linalg.solve(V.T, P.reshape(-1, sh[-1]).T).T
    return w.reshape(sh)


def bin_quadrature(edges_deg, n_q):
    """Gauss-Legendre nodes (n_bins, n_q) [deg] and weights normalised to the bin
    mean."""
    x, w = np.polynomial.legendre.leggauss(n_q)
    e = np.asarray(edges_deg, float)
    a, b = e[:-1, None], e[1:, None]
    return (
        0.5 * (a + b) + 0.5 * (b - a) * x[None],
        np.broadcast_to(0.5 * w[None], (e.size - 1, n_q)).copy(),
    )


def series(dI, tangents, az_deg):
    """sum over the tangents of dI * cos(m phi) or sin(m phi) at ``az_deg`` (nq,):
    (nq,) + dI.shape[1:]."""
    p = np.radians(np.asarray(az_deg, float))
    out = np.zeros((p.size,) + np.shape(dI)[1:])
    for (m, part), d in zip(tangents, dI):
        t = np.cos(m * p) if part == "c" else np.sin(m * p)
        out += t.reshape((-1,) + (1,) * (out.ndim - 1)) * np.asarray(d)[None]
    return out


def frame_rotation_deg(alpha, az_deg, site=None):
    """delta [deg] (wrapped to (-180, 180]): the bearing, at the point reached from
    the site along the great circle of initial bearing ``az_deg`` after the angle
    ``alpha`` [deg], minus ``az_deg`` (bearings north through east; ``boundary``
    geometry, geocentric site frame of ``boundary.SITE``)."""
    import boundary as B

    site = B.SITE if site is None else site
    up, north, east = B.site_frame(site)
    a, p = np.broadcast_arrays(
        np.radians(np.asarray(alpha, float)), np.radians(np.asarray(az_deg, float))
    )
    t = np.cos(p)[..., None] * north + np.sin(p)[..., None] * east
    P = np.cos(a)[..., None] * up + np.sin(a)[..., None] * t
    tp = -np.sin(a)[..., None] * up + np.cos(a)[..., None] * t
    _u, n2, e2 = B.local_frame(P.reshape(-1, 3))
    tp = tp.reshape(-1, 3)
    fwd = np.arctan2(np.sum(tp * e2, 1), np.sum(tp * n2, 1)).reshape(a.shape)
    return np.degrees(np.angle(np.exp(1j * (fwd - p))))


def series_phase(dI, tangents, phase):
    """Like :func:`series` with an angle per (quadrature node, ground node):
    ``phase`` (nq, n_mu0) [rad]; returns (nq,) + dI.shape[1:]."""
    ph = np.asarray(phase, float)
    out = np.zeros((ph.shape[0],) + np.shape(dI)[1:])
    for (m, part), d in zip(tangents, dI):
        t = np.cos(m * ph) if part == "c" else np.sin(m * ph)
        out += t[:, None, None, :] * np.asarray(d)[None]
    return out


def shifted_azimuth_table(
    I0,
    mu0,
    solves,
    shifts,
    space,
    az_edges,
    n_q=16,
    h_km=H_REF_KM,
    alpha=None,
    M=None,
    rotate=False,
    delta=None,
):
    """Ground intensity per azimuth bin (n_az, nE, nSk, n_mu0) with each direction's
    own shift.

    Parameters
    ----------
    I0 : array (nE, nSk, n_mu0)
        Primal (the C1 solve), the same in every solve.
    mu0 : array (n_mu0,)
        Ground cos Z nodes.
    solves : list of (dI, tangents)
        Per shift: the tangents ``dI`` (n_t, nE, nSk, n_mu0) and their
        ``[(m, part)]``.
    shifts : array (n, 2)
        Shift of each solve [deg].
    space : tuple
        Monomials of the interpolation (:func:`parse_space`).
    alpha : callable or None
        ``alpha(mu0) -> deg`` (default :func:`alpha_deg` at ``h_km``); tests force 0.
    M : int or None
        Leave out orders above M (partial sums).
    rotate : bool
        Read the field of every solve at phi + delta(alpha, phi)
        (:func:`frame_rotation_deg`); weights and quadrature stay at phi.
    delta : callable or None
        ``delta(alpha (1, n_mu0), az (nq, 1)) -> deg (nq, n_mu0)`` in place of
        :func:`frame_rotation_deg` (tests).
    """
    nodes, qw = bin_quadrature(az_edges, n_q)  # (n_az, n_q)
    az = nodes.ravel()
    al = alpha_deg(mu0, h_km) if alpha is None else np.asarray(alpha(mu0), float)
    p = np.radians(az)
    d = np.stack(
        [al[None, :] * np.sin(p)[:, None], al[None, :] * np.cos(p)[:, None]], -1
    )  # (nq, n_mu0, 2)
    w = interp_weights(shifts, space, d)  # (nq, n_mu0, n)
    acc = np.zeros((az.size,) + np.shape(I0))
    if rotate:
        fd = frame_rotation_deg if delta is None else delta
        phase = p[:, None] + np.radians(fd(al[None, :], az[:, None]))
    for i, (dI, tl) in enumerate(solves):
        keep = [k for k, (m, _p) in enumerate(tl) if M is None or m <= M]
        if rotate:
            S = series_phase(np.asarray(dI)[keep], [tl[k] for k in keep], phase)
        else:
            S = series(np.asarray(dI)[keep], [tl[k] for k in keep], az)
        acc += w[:, None, None, :, i] * S
    acc = acc.reshape(nodes.shape + np.shape(I0))
    return np.asarray(I0)[None] + np.einsum("bq,bq...->b...", qw, acc)


def solve_meta(d):
    """cost_json of every tangents file of a solve directory."""
    import glob

    return [
        json.loads(str(np.load(f)["cost_json"]))
        for f in sorted(glob.glob(os.path.join(d, "tangents_*.npz")))
    ]


def check_solves(dirs, metas):
    """The solves differ only in the shift: the same cap, M, guard, kernel set,
    spacing, half-width, h_ref and sky directory.  Returns the shifts (n, 2)."""
    keys, shifts = set(), []
    for d, ms in zip(dirs, metas):
        if not ms:
            raise SystemExit(f"{d}: no tangents file")
        sh = {tuple(m["boundary"].get("shift_deg", (0.0, 0.0))) for m in ms}
        if len(sh) != 1:
            raise SystemExit(f"{d}: tangents files with different shifts {sh}")
        shifts.append(sh.pop())
        for m in ms:
            b = m["boundary"]
            keys.add(
                (
                    b.get("cap_deg"),
                    m["M"],
                    json.dumps(m["guard"]),
                    m["ks_sha256"],
                    tuple(b["spacing_deg"]),
                    tuple(b.get("half_width_deg", (10.0, 10.0))),
                    b.get("h_ref_km", 0.0),
                    b.get("sky_dir", ""),
                )
            )
    if len(keys) != 1:
        raise SystemExit(f"the solves differ in more than the shift: {keys}")
    if len(set(shifts)) != len(shifts):
        raise SystemExit(f"a shift is repeated: {shifts}")
    return np.array(shifts, float), keys.pop()


def cells(
    solve_dirs,
    space,
    tags=("b1", "b2", "b3", "b4"),
    n_q=16,
    M=8,
    h_km=H_REF_KM,
    alpha=None,
    check_meta=True,
    loaded=None,
    rotate=False,
    delta=None,
    n_q_max=256,
    tol_q=1e-6,
):
    """Cells (species, bands, rows, 12) of the shifted assembly, ``phi_0``, and
    the check of the azimuth quadrature (``n_q`` against ``2 n_q``).

    ``loaded``: list of ``run_solve3d.load_tangents`` dicts (tests); otherwise read
    from ``solve_dirs``.  ``rotate``: the rotated assembly; its rule is doubled
    from ``n_q`` (up to ``n_q_max``) until the change is below ``tol_q``.  Returns a
    dict.
    """
    import assemble3d as A3
    import run_solve3d as RS

    if loaded is None:
        loaded = [RS.load_tangents(d, list(tags)) for d in solve_dirs]
    if check_meta:
        shifts, key = check_solves(solve_dirs, [solve_meta(d) for d in solve_dirs])
    else:
        shifts, key = np.array([ld["shift"] for ld in loaded], float), None
    ok, cond = is_unisolvent(shifts, space)
    if not ok:
        raise SystemExit(
            f"stencil {shifts.tolist()} not unisolvent in "
            f"{space_label(space)} (cond {cond:.3g})"
        )
    I0, mu0, ks = loaded[0]["I0"], loaded[0]["mu0"], loaded[0]["ks"]
    need = {(m, p) for m in range(M + 1) for p in "cs" if not (p == "s" and m == 0)}
    for ld in loaded:
        if not np.array_equal(ld["I0"], I0) or not np.array_equal(ld["mu0"], mu0):
            raise SystemExit("primal or ground nodes differ between the solves")
        if not need <= set(ld["tangents"]):
            raise SystemExit(f"missing orders: {sorted(need - set(ld['tangents']))}")
    solves = [(ld["dI"], ld["tangents"]) for ld in loaded]
    out = {}
    if not rotate:
        for nq in (n_q, 2 * n_q):
            Iaz = shifted_azimuth_table(
                I0, mu0, solves, shifts, space, A3.AZ_EDGES, nq, h_km, alpha, M
            )
            out[nq] = A3.azimuth_cells(mu0, Iaz, ks)
        conv = float(np.max(np.abs(out[2 * n_q] - out[n_q]) / np.abs(out[2 * n_q])))
    else:
        history = []
        while True:
            for nq in (n_q, 2 * n_q):
                if nq not in out:
                    Iaz = shifted_azimuth_table(
                        I0,
                        mu0,
                        solves,
                        shifts,
                        space,
                        A3.AZ_EDGES,
                        nq,
                        h_km,
                        alpha,
                        M,
                        rotate=True,
                        delta=delta,
                    )
                    out[nq] = A3.azimuth_cells(mu0, Iaz, ks)
            conv = float(np.max(np.abs(out[2 * n_q] - out[n_q]) / np.abs(out[2 * n_q])))
            history.append((n_q, conv))
            if conv <= tol_q:
                break
            if 2 * n_q > n_q_max:
                raise SystemExit(f"rotated quadrature not converged: {history}")
            n_q *= 2
    al_mu = alpha_deg(mu0, h_km) if alpha is None else np.asarray(alpha(mu0), float)
    res_rot = {}
    if rotate:
        phi = np.arange(0.0, 360.0, 0.5)
        fd = frame_rotation_deg if delta is None else delta
        dl = np.asarray(fd(al_mu[None, :], phi[:, None]), float)
        res_rot = {
            "rotate": True,
            "delta_max_deg_mu0": np.abs(dl).max(0),
            "quad_history": history,
        }
    return {
        **res_rot,
        "phi_cut": out[n_q],
        "phi_0": A3.phi0_cells(mu0, I0, ks),
        "shifts": shifts,
        "space": space,
        "cond": cond,
        "n_q": n_q,
        "quad_rel_change_2nq": conv,
        "key": key,
        "ks": ks,
        "alpha_mu0": al_mu,
        "mu0": mu0,
    }


def main(argv=None):
    import assemble as A
    import assemble3d as A3

    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument(
        "--solves",
        required=True,
        help="comma-separated solve directories (one per shift)",
    )
    ap.add_argument(
        "--space",
        default="quad",
        help="'quad' or monomials, e.g. 1,x,y,xx,yy,xy,yyy,yyyy",
    )
    ap.add_argument("--tags", default="b1,b2,b3,b4")
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--n-q", type=int, default=16)
    ap.add_argument("--h-km", type=float, default=H_REF_KM)
    ap.add_argument(
        "--rotate",
        action="store_true",
        help="read every solve at phi + delta (rotation of the local frame; "
        "reported variant V_A^rot)",
    )
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    dirs = a.solves.split(",")
    r = cells(
        dirs,
        parse_space(a.space),
        a.tags.split(","),
        a.n_q,
        a.M,
        a.h_km,
        rotate=a.rotate,
    )
    extra = {}
    if a.rotate:
        extra = {
            "rotate": np.array(True),
            "delta_max_deg_mu0": r["delta_max_deg_mu0"],
            "delta_max_deg": float(np.max(r["delta_max_deg_mu0"])),
            "quad_history_json": json.dumps(r["quad_history"]),
            "site_deg": np.asarray(__import__("boundary").SITE, float),
        }
    if r["quad_rel_change_2nq"] > 1e-6:
        raise SystemExit(
            f"azimuth quadrature not converged: " f"{r['quad_rel_change_2nq']:.2e}"
        )
    np.savez(
        a.out,
        phi_cut=r["phi_cut"],
        phi_0=r["phi_0"],
        e_band_edges_GeV=np.asarray(A.G13_BAND_EDGES),
        cosz_edges=np.asarray(A.G13_COSZ_EDGES),
        azimuth_edges_deg=np.asarray(A3.AZ_EDGES),
        species=np.array(A.G13_SPECIES),
        tags=a.tags,
        **{f"phi_cut_M{a.M}": r["phi_cut"]},
        shifts_deg=r["shifts"],
        space=space_label(r["space"]),
        vandermonde_cond=r["cond"],
        n_q=r["n_q"],
        h_km=a.h_km,
        quad_rel_change_2nq=r["quad_rel_change_2nq"],
        alpha_mu0_deg=r["alpha_mu0"],
        mu0=r["mu0"],
        solve_dirs=np.array([os.path.abspath(d) for d in dirs]),
        command=" ".join(sys.argv),
        **extra,
    )
    print(
        f"wrote {a.out}; shifts {r['shifts'].tolist()}, space "
        f"{space_label(r['space'])}, cond {r['cond']:.3g}, quadrature change "
        f"(n_q -> 2 n_q) {r['quad_rel_change_2nq']:.2e}"
        + (
            f"; rotated, n_q {r['n_q']}, largest delta "
            f"{np.max(r['delta_max_deg_mu0']):.3f} deg"
            if a.rotate
            else ""
        )
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
