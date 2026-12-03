"""The toy of stage 2 on the sphere, for the code gate G2.15(a2) (order V, V2a;
``stageA/GATES_STAGE_A_2d.md``; notes ``stageB/STAGE2_SPHERE_NOTE.md`` and its
addendum).

The plane of a great circle: the Earth's centre at the origin, positions in the
plane, directions in the plane.  The node Y = (0, R + h) (arc 0).  A direction is
given by its angle psi from the local downward vertical (at the node the global
frame is the node's frame): Omega = (sin psi, -cos psi).  At a point of polar angle
theta (from the node's vertical, towards +x) the local angle of a global direction
psi_g is psi_g + theta.  The atmosphere and the kernels of the flat toy
(``stage2_toy.py``): rho0 exp(-(r - R) / Hs) up to R + 70 km; P with interaction
length lam_p; C made by P with g delta + (1 - g) vM(kappa) on the direction grid;
C decays with the given length and does not interact.

- The member of the node: m(psi) = D(a(Y, psi)), a the arc (km, on the top circle)
  where the line through Y meets the top upstream.  Each primary of the reference
  reads D at the arc of its own line.
- The reference: C at the node, integrated along the straight line back from the
  node, each P reading its own line; no column.
- Stage 1: the column as the solver treats the curvature: each P chain reads the
  member of the node at the direction the chain has at the node's radius, on its
  descending branch (the convention "in"), i.e. m(psi_p + theta_b), theta_b the polar
  angle of that point (of the tangent point if the chain does not reach the node's
  radius); by symmetry D at a - r_t theta_b.
- The term (eq. (2) of the note): H(Y) = int ds e^{-s/lam_C} [-Omega . f_g(s)],
  f_g the C field (collided: C only) along the chain through Y, made by the P chains
  with the boundary gradient g (two components, the node's frame).  g is the
  gradient at a fixed 3D direction (eq. (2)): each P chain reads g at its own 3D
  direction psi_p (``g_read="global"``, the default; ``"chain"`` reads it at the
  chain's direction at the node's radius, psi_p + theta_b, unrotated: reported
  only).  Two switches:
  - the rotation (i): Omega in the node's frame (on; the C chain is straight, so
    this is Rot(Delta theta) Omega_loc) or the direction's components in the local
    frame of the column point (off);
  - the gradient: g_loc = the gradient of the member at a fixed local frame
    (analytic; it stands for the solver's offset members) with nothing added (off),
    or g_loc + (the conversion (ii), eq. (3)) dm/dpsi x_hat / r_Y (on), dm/dpsi
    by central differences of the member on the direction grid (step of the grid),
    as the solver differences across its line nodes.
  F0 = (off, off), F1 = (on, off), F2 = (off, on), F = (on, on).
  Reported beside them, outside the gate's variants: the gradient that this
  stage 1 leaves to the term, g_d = g_loc + dm/dpsi (x_hat / r_Y - grad theta_b)
  (eq. (3) less the part that the chains' reading at the node's radius carries
  already, dm/dpsi grad theta_b; grad theta_b = (1, -Omega_x / Omega_z) / r_Y);
  variants F2d (off) and Fd (on).
- Steps: along a line ds = dz min(1 / |Omega_z|, 20); halving dz halves every step.
- Grammage of P: the integral of rho along the line in the variable
  w = sqrt(h - h_tan) (h_tan = |b| - R), Gauss-Legendre with ``n_gl`` nodes.
"""

import numpy as np

VARIANTS = ("F0", "F1", "F2", "F", "F2d", "Fd")
_VDEF = {"F0": ("norot", "loc"), "F1": ("rot", "loc"), "F2": ("norot", "eq3"),
         "F": ("rot", "eq3"), "F2d": ("norot", "d"), "Fd": ("rot", "d")}


class SToy:
    def __init__(self, R=6371.0, Hs=7.0, z_top=70.0, rho0=1.2e-3, lam_p=90.0,
                 dec_len_km=4.0, g=0.25, kappa=2.0, forward_only=False, n_dir=360,
                 psi_offset_deg=None, n_gl=10, s_cut=25.0, g_read="global"):
        self.R, self.Hs, self.z_top, self.rho0 = R, Hs, z_top, rho0
        self.rt = R + z_top
        self.lam_p, self.dec_len = lam_p, dec_len_km
        self.n = n_dir
        step = 360.0 / n_dir
        self.dpsi = np.radians(step)
        off = 0.5 * step if psi_offset_deg is None else psi_offset_deg
        self.psi = np.radians(-180.0 + off + np.arange(n_dir) * step)
        self.ox, self.oz = np.sin(self.psi), -np.cos(self.psi)
        d = self.psi[:, None] - self.psi[None, :]
        vm = np.exp(kappa * np.cos(d))
        vm /= vm.sum(axis=0, keepdims=True)
        self.forward_only = forward_only
        self.k = np.eye(n_dir) if forward_only else g * np.eye(n_dir) + (1 - g) * vm
        self.xg, self.wg = np.polynomial.legendre.leggauss(n_gl)
        self.s_cut = s_cut
        self.g_read = g_read
        self.symmetric = bool(np.allclose(self.psi, -self.psi[::-1], atol=1e-12))

    # ------------------------------------------------------------ geometry
    def rho(self, h):
        return self.rho0 * np.exp(-np.asarray(h) / self.Hs)

    def _gdesc(self, ab, hq):
        """Grammage [g/cm2] on a line of impact |b| = ab from the top down to the
        altitude hq on its descending branch."""
        htan = ab - self.R
        w0 = np.sqrt(np.maximum(hq - htan, 0.0))
        w1 = np.sqrt(np.maximum(self.z_top - htan, 0.0))
        mid, half = 0.5 * (w1 + w0), 0.5 * (w1 - w0)
        w = mid[..., None] + half[..., None] * self.xg
        h = htan[..., None] + w * w
        f = 2.0 * self.rho(h) * (self.R + h) / np.sqrt(self.R + h + ab[..., None])
        return (f @ self.wg) * half * 1e5

    def att(self, qx, qy, ox, oz):
        """exp(-tau_P) from the top to the points (qx, qy) along (ox, oz)
        (broadcast); 0 where the line comes up from the ground."""
        b = qx * oz - qy * ox
        t = qx * ox + qy * oz
        ab = np.abs(b)
        hq = np.sqrt(qx * qx + qy * qy) - self.R
        blocked = (ab < self.R) & (t > 0)
        gd = self._gdesc(ab, hq)
        asc = (t > 0) & ~blocked
        G = gd.copy()
        if np.any(asc):
            ab_a = np.broadcast_to(ab, gd.shape)[asc]
            gt = self._gdesc(ab_a, np.maximum(ab_a - self.R, 0.0))
            G[asc] = 2 * gt - gd[asc]
        return np.where(blocked, 0.0, np.exp(-G / self.lam_p))

    def a_line(self, qx, qy, ox, oz):
        """The arc a where the line meets the top upstream."""
        b = qx * oz - qy * ox
        t = qx * ox + qy * oz
        ttop = -np.sqrt(np.maximum(self.rt ** 2 - b * b, 0.0))
        return self.rt * np.arctan2(qx + (ttop - t) * ox, qy + (ttop - t) * oz)

    def theta_b(self, qx, qy, ox, oz):
        """The polar angle of the line's point at the node's radius on its
        descending branch (the convention "in"; the tangent point if the line does
        not reach the node's radius)."""
        b = qx * oz - qy * ox
        t = qx * ox + qy * oz
        reach = np.abs(b) <= self.rY
        tY = -np.sqrt(np.maximum(self.rY ** 2 - b * b, 0.0))
        tt = np.where(reach, tY, 0.0)
        return np.arctan2(qx + (tt - t) * ox, qy + (tt - t) * oz)

    # ------------------------------------------------------------ the node
    def set_node(self, h):
        self.h = float(h)
        self.rY = self.R + self.h

    def a_node(self, psi):
        return self.a_line(0.0, self.rY, np.sin(psi), -np.cos(psi))

    def grads(self, psi, D, dD, eps=1e-5):
        """At the node, for local directions psi (any shape): the member m, and the
        gradients g_loc, g_eq3, g_d (each a pair (x, z) in the node's frame)."""
        a = self.a_node(psi)
        a_ps = (self.a_node(psi + eps) - self.a_node(psi - eps)) / (2 * eps)
        dm_fd = (D(self.a_node(psi + self.dpsi))
                 - D(self.a_node(psi - self.dpsi))) / (2 * self.dpsi)
        ox, oz = np.sin(psi), -np.cos(psi)
        oz = np.where(np.abs(oz) < 1e-9, np.copysign(1e-9, oz), oz)
        gth = (1.0 / self.rY, -ox / oz / self.rY)
        Dp = dD(a)
        g3d = (Dp * (self.rt + a_ps) * gth[0], Dp * (self.rt + a_ps) * gth[1])
        gloc = (g3d[0] - Dp * a_ps / self.rY, g3d[1])
        geq3 = (gloc[0] + dm_fd / self.rY, gloc[1])
        gd = (gloc[0] + dm_fd / self.rY - dm_fd * gth[0],
              gloc[1] - dm_fd * gth[1])
        return {"loc": gloc, "eq3": geq3, "d": gd, "m": D(a)}

    # ------------------------------------------------------------ one ray
    def _ray_geometry(self, c, dz):
        ox, oz = self.ox[c], self.oz[c]
        yy = self.rY
        tq, bq = yy * oz, -yy * ox
        s_top = tq + np.sqrt(max(self.rt ** 2 - bq * bq, 0.0))
        s_gnd = np.inf
        disc = self.R ** 2 - bq * bq
        if disc > 0 and tq - np.sqrt(disc) > 0:
            s_gnd = tq - np.sqrt(disc)
        S = min(s_top, s_gnd, self.s_cut * self.dec_len)
        ds0 = dz * min(1.0 / max(abs(oz), 1e-12), 20.0)
        n = max(int(np.ceil(S / ds0)), 2)
        s = np.linspace(0.0, S, n + 1)
        return s, -s * ox, yy - s * oz

    def ray(self, c, dz, bnds, att=None):
        """C at the node in direction c for each boundary (D, dD) of ``bnds``:
        reference, stage 1, W (D = 1) and the terms of the variants.  ``att`` may
        carry the attenuation array of this ray (from its mirror)."""
        s, qx, qy = self._ray_geometry(c, dz)
        if self.forward_only:
            pidx = np.array([c])
            kc = np.array([1.0])
        else:
            pidx = np.arange(self.n)
            kc = self.k[c]
        Pox, Poz = self.ox[pidx][None, :], self.oz[pidx][None, :]
        QX, QY = qx[:, None], qy[:, None]
        if att is None:
            att = self.att(QX, QY, Pox, Poz)
        a = self.a_line(QX, QY, Pox, Poz)
        thb = self.theta_b(QX, QY, Pox, Poz)
        psi_n = self.psi[pidx][None, :] + thb       # the direction at the node
        hq = np.sqrt(qx * qx + qy * qy) - self.R
        rate = self.rho(hq) * 1e5 / self.lam_p
        dec = np.exp(-s / self.dec_len)
        dsv = np.diff(s)
        e = np.exp(-dsv / self.dec_len)

        def trap(f):
            return float(np.sum(0.5 * (f[1:] + f[:-1]) * dsv))

        thq = np.arctan2(qx, qy)
        om = {"rot": (self.ox[c] + 0 * s, self.oz[c] + 0 * s),
              "norot": (np.sin(self.psi[c] + thq), -np.cos(self.psi[c] + thq))}
        Wv = trap(rate * (att @ kc) * dec)
        outs = []
        for D, dD in bnds:
            out = {"ref": trap(rate * ((D(a) * att) @ kc) * dec),
                   "s1": trap(rate * ((D(a - self.rt * thb) * att) @ kc) * dec),
                   "W": Wv, "n": s.size, "S": float(s[-1])}
            if dD is not None:
                gg = self.grads(psi_n if self.g_read == "chain"
                                else self.psi[pidx][None, :] + 0 * thb, D, dD)
                fg = {}
                for gname in ("loc", "eq3", "d"):
                    comp = []
                    for k in range(2):
                        prod = rate * ((gg[gname][k] * att) @ kc)
                        cj = 0.5 * dsv * (prod[:-1] + prod[1:] * e)
                        cum = np.cumsum((cj * dec[:-1])[::-1])[::-1]
                        f = np.zeros(s.size)
                        f[:-1] = cum / dec[:-1]
                        comp.append(f)
                    fg[gname] = comp
                for v, (rn, gn) in _VDEF.items():
                    src = -(om[rn][0] * fg[gn][0] + om[rn][1] * fg[gn][1])
                    out[v] = trap(src * dec)
                    out["src_" + v] = float(np.abs(src).max())
            outs.append(out)
        return outs, att

    def node_field(self, h, dz, bnds, dirs=None):
        """Every quantity at the node per direction, for each boundary of
        ``bnds`` (list of (D, dD); dD None: no terms).  On a grid symmetric about
        the vertical the attenuation of a ray is taken from its mirror."""
        self.set_node(h)
        dirs = list(range(self.n)) if dirs is None else list(dirs)
        keys = ["ref", "s1", "W", "n"] + list(VARIANTS) + ["src_" + v
                                                           for v in VARIANTS]
        res = [{k: np.full(self.n, np.nan) for k in keys} for _ in bnds]
        cache = {}
        mirror = self.symmetric and not self.forward_only
        if mirror:                       # each ray next to its mirror
            ds_ = set(dirs)
            order = []
            for c in sorted(ds_):
                if c not in order:
                    order.append(c)
                    if self.n - 1 - c in ds_ and self.n - 1 - c not in order:
                        order.append(self.n - 1 - c)
            dirs = order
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
        return res


def D_linear(gamma=0.005):
    return (lambda a: 1.0 + gamma * a), (lambda a: gamma + 0 * a)


def D_const():
    return (lambda a: 1.0 + 0 * a), (lambda a: 0 * a)


def D_quadratic(qa, L):
    return ((lambda a: 1.0 + qa * a / L + qa * (a / L) ** 2),
            (lambda a: qa / L + 2 * qa * a / L ** 2))


def elevation(t):
    """The angle between each direction and the local horizontal at the node."""
    return np.abs(np.pi / 2 - np.abs(t.psi))


def lam_set(t):
    """The directions of motion descending 2.5, 3.5, ..., 12.5 deg below the
    horizontal, on both sides (22 on the 1 deg grid with a 1/2 deg offset)."""
    dep = np.degrees(np.pi / 2 - np.abs(t.psi))
    want = np.arange(2.5, 12.6, 1.0)
    return np.array([i for i in range(t.n) if t.oz[i] < 0
                     and np.any(np.abs(dep[i] - want) < 1e-6)])


def rotation_test(m=3, mp=5, n=360, alpha=0.3137, M=8, n_sectors=36):
    """(iv/6): cos m psi + sin m' psi turned by alpha, in the toy's representation
    (samples on the direction grid, turned in the in-plane Fourier representation),
    and in the solver's representation of the azimuth (boundary.fourier_sectors on
    exact sector means).  Returns the largest error over the largest value."""
    import boundary as B

    i = np.arange(n)

    def cs(mm):
        # mm psi_i = pi (-mm n + mm (2 i + 1)) / n on the grid psi_i = -pi + (i + 1/2)
        # 2 pi / n, reduced mod 2 pi in integers: the samples to an ulp, free of
        # the rounding of the grid angles (mm ulp(pi))
        ang = np.pi * ((mm * n + mm * (2 * i + 1)) % (2 * n)) / n
        return np.cos(ang), np.sin(ang)
    cm, sm = cs(m)
    cp, sp = cs(mp)
    f = cm + sp
    # the analytic turned field, by the addition formulas
    want = (cm * np.cos(m * alpha) - sm * np.sin(m * alpha)
            + sp * np.cos(mp * alpha) + cp * np.sin(mp * alpha))
    Fk = np.fft.rfft(f)
    k = np.arange(Fk.size)
    # the turn in the toy's in-plane Fourier representation
    got = np.fft.irfft(Fk * np.exp(1j * k * alpha), n=n)
    err_toy = float(np.abs(got - want).max() / np.abs(want).max())
    cen = np.radians(B.sector_centres(n_sectors))
    a0, a1 = cen - np.pi / n_sectors, cen + np.pi / n_sectors

    def mean_cos(kk, ph):
        return (np.sin(kk * a1 + ph) - np.sin(kk * a0 + ph)) / (kk * (a1 - a0))

    def mean_sin(kk, ph):
        return (np.cos(kk * a0 + ph) - np.cos(kk * a1 + ph)) / (kk * (a1 - a0))
    V = mean_cos(m, m * alpha) + mean_sin(mp, mp * alpha)
    c, s = B.fourier_sectors(V[None], M, axis=1)
    wc = np.zeros(M + 1)
    ws = np.zeros(M + 1)
    wc[m] += np.cos(m * alpha)
    ws[m] += -np.sin(m * alpha)
    ws[mp] += np.cos(mp * alpha)
    wc[mp] += np.sin(mp * alpha)
    err_sol = float(max(np.abs(c[0] - wc).max(), np.abs(s[0] - ws).max())
                    / max(np.abs(wc).max(), np.abs(ws).max()))
    return {"toy": err_toy, "solver_azimuth": err_sol, "m": m, "mp": mp,
            "alpha": alpha}
