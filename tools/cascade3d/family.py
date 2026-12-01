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
