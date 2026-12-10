"""The joint family of cap-averaged column deficits and its reduced basis (stage A).

``$N3/c2/solver/DESIGN_NOTE_ALTITUDE.md`` section 5, step 2, and gate G2.11 of
``$N3/c2/solver/stageA/GATES_STAGE_A.md``; the family is defined in
``$N3/c2/solver/stageA/G2.11_family.md``.

A member ``M(c, phi, h, o)`` is the cap average, over the cap points Q of a cap about
the site, of the column deficit at the node of Q's line of sight (ground cos Z c,
arrival azimuth phi in Q's frame) at altitude h, moved by the attachment offset o,
read in the frame of Q transported along the line of sight:

- node: the point at the angle ``alpha(c, h)`` from Q along the bearing phi
  (``boundary.column_angle_deg``: the line's crossing of h lies towards the arrival
  azimuth), at altitude h;
- offset o: none; ``L`` km east, west, north or south of the node (along the
  great circle of that bearing at the node, the angle ``L / (R + h)``); or ``L`` km
  up or down the line of sight itself (the point of the straight line at that path
  length upstream / downstream, whose altitude and ground position follow);
- the column (``boundary.column_deficit``'s geometry, mode "sector"; the tangent
  nodes in the tables' convention) at the moved point, with the arrival azimuths
  of Q's frame carried to the point by parallel transport along the great circles
  (rotation ``rho``: the reference direction keeps its angle with each geodesic).

The members are linear in the ground deficits, so each is computed from the
``deficit_lines`` of the ground tables.  The vector of a member is its orders 0..M
(cosine, sine; ``boundary.fourier_sectors``) per line node, bin and nucleon,
divided by the B0 of that bin and nucleon (bins with B0 > 0; no sine part at m = 0):
the measure of the stencil check of G2.4(b) on the line nodes (the chains are linear
interpolations of the line nodes, so the largest entry on the chains is at most the
largest on the line nodes).

Pieces: :func:`transport_rotation_deg`, :func:`offset_point`, :func:`member`,
:func:`member_vector`, :func:`pod`, :func:`rank_for`.
"""

import numpy as np

import boundary as B

R_E_KM = B.R_EARTH_CM / 1e5
OFFSET_DIRS = ("E", "W", "N", "S", "up", "down")
#: below this horizontal part of the inward velocity the line is the vertical
VERTICAL_TOL = 1e-12


def transport_rotation_deg(bearing_deg, fwd_deg):
    """Rotation [deg] of a frame carried along a geodesic leaving at the bearing
    ``bearing_deg`` and arriving with the forward bearing ``fwd_deg``: an azimuth
    psi of the starting frame is the local azimuth ``psi + rho`` at the end,
    ``rho = fwd - bearing`` (wrapped to (-180, 180])."""
    d = np.asarray(fwd_deg, float) - np.asarray(bearing_deg, float)
    return np.degrees(np.angle(np.exp(1j * np.radians(d))))


def offset_point(rh, h_km, phi_deg, c, offset, L_km):
    """The attachment point of a node and the rotation of the frame there.

    Parameters
    ----------
    rh : (3,) unit position of the node's ground point (the node is ``h_km`` above).
    phi_deg : arrival azimuth of the line of sight in the node's local frame.
    c : ground cos Z of the line of sight (for "up" / "down").
    offset : None or one of :data:`OFFSET_DIRS`.
    L_km : the offset length.

    Returns ``(rh2 (3,), h2_km, rot_deg)``: unit position and altitude of the moved
    point, and the rotation (local azimuth at the moved point = azimuth at the node
    + rot)."""
    rh = np.asarray(rh, float)
    if offset is None or L_km == 0.0:
        return rh, float(h_km), 0.0
    R = R_E_KM
    if offset in ("E", "W", "N", "S"):
        brg = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}[offset]
        p, fwd = B.geodesic(rh, brg, np.degrees(L_km / (R + h_km)))
        return p, float(h_km), float(transport_rotation_deg(brg, fwd))
    if offset not in ("up", "down"):
        raise ValueError(offset)
    up, north, east = (v[0] for v in B.local_frame(rh[None]))
    zh = np.arcsin(np.sqrt(max(1 - c * c, 0.0)) * R / (R + h_km))
    u = B.arrival_velocity(up, north, east, np.array(np.cos(zh)),
                           np.array(phi_deg))                 # inward velocity
    x = (R + h_km) * rh + (-1.0 if offset == "up" else 1.0) * L_km * u
    r2 = np.linalg.norm(x)
    rh2 = x / r2
    h2 = r2 - R
    if h2 < 0:
        raise ValueError("offset below the ground")
    # the line keeps its direction; its arrival azimuth at the moved point
    up2, n2, e2 = (v[0] for v in B.local_frame(rh2[None]))
    hor = np.hypot(u @ e2, u @ n2)
    if hor <= VERTICAL_TOL:
        # G2.16 / order AD: on the vertical the line has no horizontal part and no
        # azimuth; the moved point is on the same vertical and the frame is not turned
        return rh2, float(h2), 0.0
    az2 = np.degrees(np.arctan2(-u @ e2, -u @ n2))
    return rh2, float(h2), float(transport_rotation_deg(phi_deg, az2))


def cap_points(radius_deg, n_quad):
    """Cap quadrature of ``LocationGrid.cap_weights`` as points: x, y [deg], w."""
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    a = np.radians(radius_deg) * 0.5 * (xg + 1.0)
    wa = np.radians(radius_deg) * 0.5 * wg * np.sin(a)
    nb = 2 * n_quad
    b = 2 * np.pi * (np.arange(nb) + 0.5) / nb
    A_, B_ = np.meshgrid(a, b, indexing="ij")
    W = np.repeat(wa[:, None], nb, axis=1).ravel()
    return ((np.degrees(A_) * np.sin(B_)).ravel(),
            (np.degrees(A_) * np.cos(B_)).ravel(), W / W.sum())


def column_at(rh, h_km, rot_deg, Dl, grid, nodes, n_q=4, n_sectors=B.N_SECTORS,
              site=B.SITE):
    """Column deficit (nn, ns, nE, 2) at altitude ``h_km`` above the unit position
    ``rh``, sectors in a frame turned by ``rot_deg`` against the local one (azimuth
    psi of that frame = local psi + rot); ``Dl``: node index -> deficit_lines."""
    nn = np.asarray(nodes["kind"]).size
    psi = (np.arange(n_sectors)[:, None] + (np.arange(n_q)[None] + 0.5) / n_q) * (
        360.0 / n_sectors)
    az = np.broadcast_to(psi[None] + rot_deg, (nn, n_sectors, n_q)) % 360.0
    x, y = B.xy_of(rh[None], site)
    gx, gy, gaz, absent = B.column_geometry((float(x[0]), float(y[0])), h_km, nodes,
                                            az, "table", site)
    idx, w, inside = grid.weights_xy(gx.ravel(), gy.ravel())
    if not np.all(inside):
        raise ValueError("a line leaves the location grid")
    sec = (np.floor(gaz / (360.0 / n_sectors)).astype(int) % n_sectors).ravel()
    ii = np.broadcast_to(np.arange(nn)[:, None, None], az.shape).ravel()
    some = next(iter(Dl.values()))
    acc = np.zeros((az.size,) + some.shape[2:])
    for k in range(4):
        pk, wk = idx[:, k], w[:, k]
        for p in np.unique(pk[wk > 0]):
            s = np.flatnonzero((pk == p) & (wk > 0))
            acc[s] += wk[s, None, None] * Dl[int(p)][ii[s], sec[s]]
    return acc.reshape((nn, n_sectors, n_q) + some.shape[2:]).mean(axis=2)


def member(c, phi_deg, h_km, offset, L_km, Dl, grid, nodes, radius_deg=10.0,
           n_quad=12, n_q=4, site=B.SITE):
    """The member M(c, phi, h, o) on the line nodes (nn, ns, nE, 2)."""
    xs, ys, W = cap_points(radius_deg, n_quad)
    al = float(np.degrees(np.arccos(np.clip(c, -1, 1))) - np.degrees(np.arcsin(
        np.sin(np.arccos(np.clip(c, -1, 1))) * R_E_KM / (R_E_KM + h_km))))
    qs = B.pos_from_xy(xs, ys, site)
    out = None
    for q in range(xs.size):
        if al > 0:
            p, fwd = B.geodesic(qs[q], phi_deg, al)
            rot1 = float(transport_rotation_deg(phi_deg, fwd))
        else:
            p, rot1 = qs[q], 0.0
        p2, h2, rot2 = offset_point(p, h_km, phi_deg + rot1, c, offset, L_km)
        D = W[q] * column_at(p2, h2, rot1 + rot2, Dl, grid, nodes, n_q,
                             site=site)
        out = D if out is None else out + D
    return out


def member_vector(Dm, b0, M=8):
    """Vector of a member (line node, order, part, bin, nucleon) / B0, with the
    entries of B0 = 0 and the sine part of m = 0 left out."""
    c, s = B.fourier_sectors(Dm, M, axis=1)             # (nn, M+1, nE, 2)
    b0t = np.asarray(b0, float).T
    ok = b0t > 0
    v = np.stack([c, s], 2) / np.where(ok, b0t, 1.0)    # (nn, M+1, 2, nE, 2)
    keep = np.broadcast_to(ok, v.shape).copy()
    keep[:, 0, 1] = False
    return v[keep]


def pod(X):
    """POD of the training vectors X (n_members, dim): (U (r, dim) orthonormal
    modes, singular values s)."""
    _u, s, vt = np.linalg.svd(np.asarray(X, float), full_matrices=False)
    return vt, s


def residual_max(U, Y, r):
    """Largest |entry| of Y - P_r Y (P_r: projection on the first r modes)."""
    Y = np.atleast_2d(np.asarray(Y, float))
    if r == 0:
        return float(np.abs(Y).max())
    Ur = U[:r]
    return float(np.abs(Y - (Y @ Ur.T) @ Ur).max())


def rank_for(U, Y, tol, r_max=None):
    """Smallest r with every entry of every member of Y within ``tol`` of its
    projection (None if no r up to ``r_max`` does), and the worst entry per r."""
    r_max = U.shape[0] if r_max is None else min(r_max, U.shape[0])
    worst = [residual_max(U, Y, r) for r in range(r_max + 1)]
    for r, v in enumerate(worst):
        if v <= tol:
            return r, worst
    return None, worst


# ---------------------------------------------------------------------------
# stage A, phase 1b: vectorised members in forbidden-share space
# ---------------------------------------------------------------------------
def smooth_tables(F, grid, degree=3):
    """Location-smoothed copy of per-node arrays ``F`` (node -> array): per entry,
    the least-squares polynomial of total degree ``degree`` in (x, y) over the
    nodes of ``grid`` (the hat matrix of ``g2_4b_pre.Field``)."""
    P = sorted(F)
    x, y = grid.x[P], grid.y[P]
    X = np.stack([x ** i * y ** j for i in range(degree + 1)
                  for j in range(degree + 1 - i)], 1) / 10.0 ** np.array(
        [i + j for i in range(degree + 1) for j in range(degree + 1 - i)])
    H = X @ np.linalg.pinv(X)
    S = np.stack([F[p] for p in P])
    Sm = np.tensordot(H, S, axes=(1, 0))
    return {p: Sm[i] for i, p in enumerate(P)}


def _alpha_deg(cosz, h_km):
    z = np.arccos(np.clip(cosz, -1, 1))
    return np.degrees(z - np.arcsin(np.sin(z) * R_E_KM / (R_E_KM + h_km)))


def column_many(rh, h_km, rot_deg, wq, Fst, grid, nodes, n_q=4, az_interp=False,
                n_sectors=B.N_SECTORS, site=B.SITE, tangent="table", table_w=None):
    """Weighted sum over points of the columns of the per-node arrays ``Fst``
    (n_tables, nn, ns, ...; index = grid node) at the points ``rh`` (nP, 3) and
    altitudes ``h_km`` (nP,), sectors in frames turned by ``rot_deg`` (nP,), weights
    ``wq`` (nP,).  Tangent nodes in the tables' convention; mode "sector" (``n_q``
    midpoints per sector; ``az_interp``: the table read linearly in azimuth between
    sector centres instead of piecewise constant)."""
    rh = np.asarray(rh, float)
    nP = rh.shape[0]
    kind = np.asarray(nodes["kind"])
    cz = np.asarray(nodes["cosz"], float)
    nn = kind.size
    hh = np.asarray(h_km, float)[:, None]
    ang = np.where(kind[None] == 0, _alpha_deg(cz[None], hh), 0.0)   # (nP, nn)
    out_b = np.zeros((nP, nn), bool)
    if tangent in ("in", "out"):
        # tangent nodes through the point (stage A, phase 1c, C3): the tangent point
        # ahead ("in") or behind ("out") at beta; h_t >= h: no such line, the
        # tables' convention is kept
        ht = np.asarray(nodes["ht_km"], float)[None]
        rt = R_E_KM + ht
        with np.errstate(invalid="ignore"):
            beta = np.degrees(np.arccos(np.clip(rt / (R_E_KM + hh), -1.0, 1.0)))
        through = (kind[None] == 1) & (ht < hh)
        ang = np.where(through, beta, ang)
        if tangent == "out":
            out_b = through
    elif tangent != "table":
        raise ValueError("tangent: 'table', 'in' or 'out'")
    psi = (np.arange(n_sectors)[:, None] + (np.arange(n_q)[None] + 0.5) / n_q) * (
        360.0 / n_sectors)
    az = (psi[None, None] + np.asarray(rot_deg)[:, None, None, None]) % 360.0
    az = np.broadcast_to(az, (nP, nn, n_sectors, n_q))
    A = np.broadcast_to(ang[:, :, None, None], az.shape)
    OB = np.broadcast_to(out_b[:, :, None, None], az.shape)
    p, fwd = B.geodesic(rh[:, None, None, None, :], np.where(OB, az, az + 180.0), A)
    gaz = np.where(A == 0.0, az, np.where(OB, fwd % 360.0, (fwd + 180.0) % 360.0))
    gx, gy = B.xy_of(p.reshape(-1, 3), site)
    idx, w, inside = grid.weights_xy(gx, gy)
    if not np.all(inside):
        raise ValueError("a line leaves the location grid")
    width = 360.0 / n_sectors
    if az_interp:
        f = (gaz.ravel() / width) - 0.5
        s0 = np.floor(f).astype(int)
        t = f - s0
        secs = ((s0 % n_sectors, 1.0 - t), ((s0 + 1) % n_sectors, t))
    else:
        secs = ((np.floor(gaz.ravel() / width).astype(int) % n_sectors, 1.0),)
    ii = np.broadcast_to(np.arange(nn)[None, :, None, None], az.shape).ravel()
    wp = np.broadcast_to(np.asarray(wq)[:, None, None, None] / n_q, az.shape).ravel()
    out = np.zeros((nn, n_sectors) + Fst.shape[3:])
    tail = Fst.shape[3:]
    for c in range(4):
        for sec, ws in secs:
            val = Fst[idx[:, c], ii, sec].reshape(az.shape + tail)
            wt = (w[:, c] * ws * wp).reshape(az.shape)
            # the entries are laid out as (point, node, sector, sub-azimuth): the
            # sum over points and sub-azimuths is a contraction, no scatter
            out += np.einsum("pnsq,pnsq...->ns...", wt, val)
            if table_w is not None:
                # stage A, phase 1d (D3): the bilinear weight each table receives
                table_w += np.bincount(idx[:, c], weights=wt.ravel(),
                                       minlength=table_w.size)
    return out


def member_many(c, phi_deg, h_km, offset, L_km, Fst, grid, nodes, radius_deg=10.0,
                n_quad=12, n_q=4, az_interp=False, chunk=16, site=B.SITE,
                tangent="table", table_w=None):
    """The member M(c, phi, h, o) of the per-node arrays ``Fst`` (as
    :func:`member`, vectorised over the cap points by chunks)."""
    xs, ys, W = cap_points(radius_deg, n_quad)
    al = float(_alpha_deg(c, h_km))
    qs = B.pos_from_xy(xs, ys, site)
    pts, hs, rots = [], [], []
    for q in range(xs.size):
        if al > 0:
            p, fwd = B.geodesic(qs[q], phi_deg, al)
            rot1 = float(transport_rotation_deg(phi_deg, fwd))
        else:
            p, rot1 = qs[q], 0.0
        p2, h2, rot2 = offset_point(p, h_km, phi_deg + rot1, c, offset, L_km)
        pts.append(p2)
        hs.append(h2)
        rots.append(rot1 + rot2)
    pts, hs, rots = np.array(pts), np.array(hs), np.array(rots)
    out = None
    for i in range(0, xs.size, chunk):
        s = slice(i, i + chunk)
        o = column_many(pts[s], hs[s], rots[s], W[s], Fst, grid, nodes, n_q,
                        az_interp, site=site, tangent=tangent, table_w=table_w)
        out = o if out is None else out + o
    return out


class RectGrid:
    """Bilinear weights on a rectilinear grid of the azimuthal-equidistant map (any
    increasing axes; the wide tables of plan R10: x every 5 deg, y every 2.5 deg
    for |y| <= 10 and every 5 deg beyond).  The interface of
    ``boundary.LocationGrid`` that the boundary code uses: ``n``, ``x``, ``y``,
    ``site``, ``node_index``, ``check_table``, ``positions``, ``weights_xy``,
    ``weights``, ``cap_weights``.  Node index ``i * ny + j``."""

    def __init__(self, axis_x, axis_y, site=B.SITE):
        self.axis_x = np.asarray(axis_x, float)
        self.axis_y = np.asarray(axis_y, float)
        if np.any(np.diff(self.axis_x) <= 0) or np.any(np.diff(self.axis_y) <= 0):
            raise ValueError("axes must increase")
        self.site = tuple(site)
        X, Y = np.meshgrid(self.axis_x, self.axis_y, indexing="ij")
        self.x, self.y = X.ravel(), Y.ravel()
        self.n = self.x.size

    def node_index(self, x, y):
        i = int(np.flatnonzero(np.abs(self.axis_x - x) < 1e-9)[0])
        j = int(np.flatnonzero(np.abs(self.axis_y - y) < 1e-9)[0])
        return i * self.axis_y.size + j

    def check_table(self, table, p, tol=1e-9):
        xy = np.asarray(table.xy, float)
        if abs(xy[0] - self.x[p]) > tol or abs(xy[1] - self.y[p]) > tol:
            raise ValueError(f"table at {tuple(xy)} is not node {p}")

    def positions(self):
        return B.pos_from_xy(self.x, self.y, self.site)

    def weights_xy(self, x, y):
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        ax, ay = self.axis_x, self.axis_y
        nx, ny = ax.size, ay.size
        inside = ((x >= ax[0] - 1e-12) & (x <= ax[-1] + 1e-12) & (y >= ay[0] - 1e-12)
                  & (y <= ay[-1] + 1e-12))
        i0 = np.clip(np.searchsorted(ax, x, side="right") - 1, 0, nx - 2)
        j0 = np.clip(np.searchsorted(ay, y, side="right") - 1, 0, ny - 2)
        tx = np.clip((x - ax[i0]) / (ax[i0 + 1] - ax[i0]), 0.0, 1.0)
        ty = np.clip((y - ay[j0]) / (ay[j0 + 1] - ay[j0]), 0.0, 1.0)
        idx = np.stack([i0 * ny + j0, (i0 + 1) * ny + j0, i0 * ny + j0 + 1,
                        (i0 + 1) * ny + j0 + 1], 1)
        w = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1)
        return idx, w, inside

    def weights(self, points):
        x, y = B.xy_of(points, self.site)
        return self.weights_xy(x, y)

    def cap_weights(self, radius_deg, n_quad=100, shift=(0.0, 0.0)):
        xs, ys, W = cap_points(radius_deg, n_quad)
        idx, w, inside = self.weights_xy(xs + shift[0], ys + shift[1])
        if not np.all(inside):
            raise ValueError("cap (with its shift) leaves the grid")
        out = np.zeros(self.n)
        np.add.at(out, idx.ravel(), (w * W[:, None]).ravel())
        return out / out.sum()


def r10_axes(radius=24.76):
    """Axes of plan R10 covering the disk of ``radius`` degrees with whole cells."""
    m = 5.0 * np.ceil(radius / 5.0)
    ax = np.arange(-m, m + 1e-9, 5.0)
    ay = np.unique(np.concatenate([np.arange(-m, m + 1e-9, 5.0),
                                   np.arange(-10.0, 10.0 + 1e-9, 2.5)]))
    return ax, ay
