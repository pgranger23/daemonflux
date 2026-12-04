"""The toy behind the code gate G2.15(a3) (order Y, Y1; ``stageA/GATES_STAGE_A_2j.md``;
plan ``stageB/stage2/toy_form/PLAN_Y1.md``): the corrected form of the term of
stage 2 on the sphere, on the committed toy ``stage2_toy_sphere.py`` (imported, not
changed).

- (A), in the column: g_A = P^T grad_perp m, P = I - Omega r^T / (Omega . r), with
  grad_perp m = D'(a(Y, psi)) r_t / r_Y the change of the member along the node's
  circle at a fixed local frame (exact in the plane); in the plane
  g_A = (g, -g Omega_x / Omega_z).  Computed directly, no difference in psi.  It
  takes the slot "loc" of the toy's gradients, so the toy's variant "F1" (with the
  rotation (i)) is (A) and "F0" (without) is (A0); F, Fd, F2, F2d are those of (a2).
- (B), the crossing taken exactly: each primary at q with direction p carries
  delta = (Y_b - Y) . grad_perp m at the direction the line has at Y_b, i.e.
  D'(a(Y, psi_p + theta_b)) r_t theta_b, theta_b the toy's "in" crossing (descending
  crossing; tangent point if the line does not reach r_Y; the other crossing for a
  line that ascends at Y); B is the line integral along the chain through the node
  of what the primaries produce with it, on the toy's points and quadrature.
- G(R): the directions whose line through the node meets the ground downstream:
  o_z < 0 and r_Y |sin psi| < R.  The carried term: B on G(R_E), (A) elsewhere.
- ``out_of_plane_check``: test 8 (a sphere, no kernel).
"""

import numpy as np

import stage2_toy_sphere as T

VARIANTS = ("A", "A0", "B", "F", "Fd", "F2", "F2d")
_SLOT = {"A": "F1", "A0": "F0", "F": "F", "Fd": "Fd", "F2": "F2", "F2d": "F2d"}


class FormToy(T.SToy):
    block = 256

    def att(self, qx, qy, ox, oz):
        qx, qy, ox, oz = np.broadcast_arrays(qx, qy, ox, oz)
        if qx.ndim < 2 or qx.shape[0] <= self.block:
            return super().att(qx, qy, ox, oz)
        out = np.empty(qx.shape)
        for i in range(0, qx.shape[0], self.block):
            s = slice(i, i + self.block)
            out[s] = super().att(qx[s], qy[s], ox[s], oz[s])
        return out

    def grad_perp(self, psi, dD):
        return dD(self.a_node(psi)) * self.rt / self.rY

    def g_A(self, psi, dD):
        g = self.grad_perp(psi, dD)
        ox, oz = np.sin(psi), -np.cos(psi)
        oz = np.where(np.abs(oz) < 1e-9, np.copysign(1e-9, oz), oz)
        return (g, -g * ox / oz)

    def grads(self, psi, D, dD, eps=1e-5):
        out = super().grads(psi, D, dD, eps)
        out["loc"] = self.g_A(psi, dD)
        return out

    def ray(self, c, dz, bnds, att=None):
        outs, att_c = super().ray(c, dz, bnds, att)
        s, qx, qy = self._ray_geometry(c, dz)
        if self.forward_only:
            pidx, kc = np.array([c]), np.array([1.0])
        else:
            pidx, kc = np.arange(self.n), self.k[c]
        QX, QY = qx[:, None], qy[:, None]
        Pox, Poz = self.ox[pidx][None, :], self.oz[pidx][None, :]
        a = self.a_line(QX, QY, Pox, Poz)
        thb = self.theta_b(QX, QY, Pox, Poz)
        rate = self.rho(np.sqrt(qx * qx + qy * qy) - self.R) * 1e5 / self.lam_p
        dec = np.exp(-s / self.dec_len)
        dsv = np.diff(s)
        for o, (D, dD) in zip(outs, bnds):
            if dD is None:
                continue
            delta = dD(a - self.rt * thb) * self.rt * thb
            f = rate * ((delta * att_c) @ kc) * dec
            o["B"] = float(np.sum(0.5 * (f[1:] + f[:-1]) * dsv))
        return outs, att_c

    def node_field(self, h, dz, bnds, dirs=None):
        """As the toy's, with "B" kept, and the variants under the names of (a3)."""
        self.set_node(h)
        dirs = list(range(self.n)) if dirs is None else list(dirs)
        res = [{k: np.full(self.n, np.nan) for k in
                ("ref", "s1", "W", "n", "B") + T.VARIANTS
                + tuple("src_" + v for v in T.VARIANTS)} for _ in bnds]
        mirror = self.symmetric and not self.forward_only
        if mirror:
            ds_ = set(dirs)
            order = []
            for c in sorted(ds_):
                if c not in order:
                    order.append(c)
                    if self.n - 1 - c in ds_ and self.n - 1 - c not in order:
                        order.append(self.n - 1 - c)
            dirs = order
        cache = {}
        for c in dirs:
            cm = self.n - 1 - c
            att = None
            if mirror and cm in cache:
                att = cache.pop(cm)[:, ::-1]
            outs, att_c = self.ray(c, dz, bnds, att)
            if mirror and cm in dirs and cm not in cache and att is None:
                cache[c] = att_c
            for r, o in zip(res, outs):
                for k, v in o.items():
                    if k in r:
                        r[k][c] = v
        out = []
        for r in res:
            d = {k: r[k] for k in ("ref", "s1", "W", "n", "B")}
            for v, slot in _SLOT.items():
                d[v] = r[slot]
                d["src_" + v] = r["src_" + slot]
            out.append(d)
        return out


def G_set(t, R=None):
    """The directions read from the ground at the node of ``t`` (set_node first)."""
    R = t.R if R is None else R
    return (t.oz < 0) & (t.rY * np.abs(np.sin(t.psi)) < R)


def carried(r, G):
    """The carried term: B on G, (A) elsewhere."""
    return np.where(G, r["B"], r["A"])


# ---------------------------------------------------------------- test 8
def _GE(d):
    return 1.0 + 0.3 * d[..., 2] + 0.2 * d[..., 0]


def _GN(d):
    return -0.5 + 0.4 * d[..., 1] + 0.1 * d[..., 0] * d[..., 1]


def _transport(yb, y, v):
    """Rotate v by the rotation that carries the unit vector yb to y along the
    great circle (Rodrigues)."""
    ax = np.cross(yb, y)
    sn = np.linalg.norm(ax, axis=-1, keepdims=True)
    cs = np.sum(yb * y, axis=-1, keepdims=True)
    k = np.where(sn > 0, ax / np.where(sn > 0, sn, 1.0), 0.0)
    kv = np.cross(k, v)
    return v * cs + kv * sn + k * np.sum(k * v, axis=-1, keepdims=True) * (1 - cs)


def out_of_plane_check(eps, n=1000, seed=20261204, rY=6391.0, rmin=0.1):
    """E(eps): the largest |delta(xi) - xi . g_d| / (|xi| |grad_perp m|) over n pairs.
    delta = <log_Y(Y_b), G(T Omega)>, Y_b the crossing of r_Y nearest Y + xi
    (plan, point 4 of the readings); g_d = P^T (G_E, G_N, 0) at Omega."""
    rng = np.random.default_rng(seed)
    Om = []
    while len(Om) < n:
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        if abs(v[2]) >= rmin:
            Om.append(v)
    Om = np.array(Om)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    out = {}
    z = np.array([0.0, 0.0, 1.0])
    Y = rY * z
    for e in np.atleast_1d(eps):
        xi = e * rY * u
        X0 = Y + xi
        b = np.sum(X0 * Om, axis=1)
        cc = (np.sum(xi * xi, axis=1) + 2 * rY * xi[:, 2])     # |X0|^2 - rY^2
        sq = np.sqrt(b * b - cc)
        s = -cc / (b + np.sign(b) * sq)                        # the root nearest 0
        Yb = X0 + s[:, None] * Om
        yb = Yb / np.linalg.norm(Yb, axis=1, keepdims=True)
        cosg = np.clip(yb @ z, -1, 1)
        tan = yb - cosg[:, None] * z
        tn = np.linalg.norm(tan, axis=1, keepdims=True)
        logv = rY * np.arccos(cosg)[:, None] * tan / np.where(tn > 0, tn, 1.0)
        Td = _transport(yb, np.broadcast_to(z, yb.shape), Om)
        delta = logv[:, 0] * _GE(Td) + logv[:, 1] * _GN(Td)
        G = np.stack([_GE(Om), _GN(Om), np.zeros(n)], 1)
        gd = G - z[None, :] * (np.sum(Om * G, axis=1) / Om[:, 2])[:, None]
        lin = np.sum(xi * gd, axis=1)
        gn = np.linalg.norm(G, axis=1)
        out[float(e)] = float(np.max(np.abs(delta - lin)
                                     / (np.linalg.norm(xi, axis=1) * gn)))
    return out


def plane_check(h=20.0):
    """g_d of the check (P^T (g, 0, 0) with the toy's grad_perp) against the toy's
    g_A at the 360 directions: largest |difference| / |g_A|."""
    t = FormToy()
    t.set_node(h)
    D, dD = T.D_linear()
    gA = np.stack(t.g_A(t.psi, dD))
    g = t.grad_perp(t.psi, dD)
    Om = np.stack([t.ox, np.zeros(t.n), t.oz], 1)
    G = np.stack([g, np.zeros(t.n), np.zeros(t.n)], 1)
    z = np.array([0.0, 0.0, 1.0])
    gd = G - z[None, :] * (np.sum(Om * G, axis=1) / Om[:, 2])[:, None]
    d = np.stack([gd[:, 0], gd[:, 2]])
    return float(np.max(np.linalg.norm(d - gA, axis=0) / np.linalg.norm(gA, axis=0)))
