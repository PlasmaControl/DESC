"""Henneberg-style poloidal angle for DESC fixed-boundary equilibria (prototype).

Henneberg, Helander & Drevlak (JPP 2021), as used by SPECTRE's inface_repr="henn":
in a frame rotating with the elongation, R = R0H + rho cos(a phi) - zeta sin(a phi),
Z = Z0H + rho sin(a phi) + zeta cos(a phi), with zeta = b(phi) sin(theta - a phi),
a = alpha_fac * NFP / 2. This fixes theta on every surface.

1. reparam_boundary: relabel theta on the boundary so it is in Henneberg form.
2. henneberg_rows: linear condition on (R_lmn, Z_lmn): at every interior (rho, phi)
   the rotated vertical coordinate has no theta content besides a constant and
   sin(theta - a phi). Rows are made orthonormal and orthogonal to the boundary rows.
"""
import numpy as np

from desc.geometry import FourierRZToroidalSurface
from desc.grid import LinearGrid


def zeta_rot(R, Z, phi, alpha):
    return -R * np.sin(alpha * phi) + Z * np.cos(alpha * phi)


def reparam_boundary(surf, alpha_fac, s_hand=1, M=None, N=None, nth=2048, nphi=None, ntheta_fit=None):
    NFP = surf.NFP
    M = M or surf.M
    N = N or surf.N
    alpha = 0.5 * NFP * alpha_fac
    nphi = nphi or max(4 * N + 8, 16)
    ntheta_fit = ntheta_fit or 4 * M + 8
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    phis = np.linspace(0, 2 * np.pi / NFP, nphi, endpoint=False)
    g = LinearGrid(theta=th, zeta=phis, NFP=NFP)
    d = surf.compute(["R", "Z"], grid=g)
    # LinearGrid node order: theta fastest, then rho, then zeta
    R = np.asarray(d["R"]).reshape(nphi, nth)
    Z = np.asarray(d["Z"]).reshape(nphi, nth)
    tht = np.linspace(0, 2 * np.pi, ntheta_fit, endpoint=False)
    out_R, out_Z, out_t, out_p = [], [], [], []
    worst_jump = 0.0
    for j, ph in enumerate(phis):
        zr = zeta_rot(R[j], Z[j], ph, alpha)
        # refined extrema by parabola through the 3 nearest samples
        def ext(i, f):
            y0, y1, y2 = f[i - 1], f[i], f[(i + 1) % nth]
            den = y0 - 2 * y1 + y2
            return y1 - 0.125 * (y2 - y0) ** 2 / den if den != 0 else y1
        zmax, zmin = ext(np.argmax(zr), zr), ext(np.argmin(zr), zr)
        Q, h = 0.5 * (zmax + zmin), 0.5 * (zmax - zmin)
        s = np.sign(np.sum((zr - Q) * np.sin(th - s_hand * alpha * ph)))
        w = np.clip((zr - Q) / (s * h), -1, 1)
        dw = np.roll(w, -1) - np.roll(w, 1)
        u = np.where(dw >= 0, np.arcsin(w), np.pi - np.arcsin(w))
        tn = u + s_hand * alpha * ph
        tn = th + np.angle(np.exp(1j * (tn - th)))  # branch nearest old theta
        # must increase monotonically around the curve
        dt = np.diff(np.append(tn, tn[0] + 2 * np.pi))
        worst_jump = max(worst_jump, np.max(np.abs(dt)) / (2 * np.pi / nth))
        if np.any(dt <= 0):
            raise ValueError(f"theta map not monotonic at phi={ph:.3f}")
        tp = np.concatenate([tn - 2 * np.pi, tn, tn + 2 * np.pi])
        Rp, Zp = np.tile(R[j], 3), np.tile(Z[j], 3)
        out_R.append(np.interp(tht, tp, Rp))
        out_Z.append(np.interp(tht, tp, Zp))
        out_t.append(tht)
        out_p.append(np.full_like(tht, ph))
    Rn, Zn = np.concatenate(out_R), np.concatenate(out_Z)
    tt, pp = np.concatenate(out_t), np.concatenate(out_p)
    coords = np.stack([Rn, pp, Zn], axis=1)
    new = FourierRZToroidalSurface.from_values(
        coords, tt, None, M=M, N=N, NFP=NFP, sym=surf.sym, check_orientation=False
    )
    return new, worst_jump


def curve_dist(s1, s2, nphi=8, n=2000):
    """max point-to-polyline distance between two surfaces' cross-sections."""
    NFP = s1.NFP
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    phis = np.linspace(0, 2 * np.pi / NFP, nphi, endpoint=False)
    g = LinearGrid(theta=th, zeta=phis, NFP=NFP)
    a = s1.compute(["R", "Z"], grid=g)
    b = s2.compute(["R", "Z"], grid=g)
    P = np.stack([a["R"], a["Z"]], 1).reshape(nphi, n, 2)
    Q = np.stack([b["R"], b["Z"]], 1).reshape(nphi, n, 2)
    worst = 0
    for j in range(nphi):
        A, B = Q[j], np.roll(Q[j], -1, 0)
        AB = B - A
        for p in P[j][::5]:
            t = np.clip(np.sum((p - A) * AB, 1) / np.sum(AB * AB, 1), 0, 1)
            worst = max(worst, np.min(np.linalg.norm(A + t[:, None] * AB - p, axis=1)))
    return worst


def henneberg_violation(surf, alpha_fac, s_hand=1, nth=256, nphi=16):
    """rms of the non-Henneberg theta content of the rotated vertical coordinate."""
    NFP = surf.NFP
    alpha = 0.5 * NFP * alpha_fac
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    phis = np.linspace(0, 2 * np.pi / NFP, nphi, endpoint=False)
    d = surf.compute(["R", "Z"], grid=LinearGrid(theta=th, zeta=phis, NFP=NFP))
    R = np.asarray(d["R"]).reshape(nphi, nth)
    Z = np.asarray(d["Z"]).reshape(nphi, nth)
    tot = 0
    for j, ph in enumerate(phis):
        zr = zeta_rot(R[j], Z[j], ph, alpha)
        Bm = np.stack([np.ones(nth), np.sin(th - s_hand * alpha * ph)], 1)
        c, *_ = np.linalg.lstsq(Bm, zr, rcond=None)
        tot += np.mean((zr - Bm @ c) ** 2)
    return np.sqrt(tot / nphi)


def henneberg_rows(eq, alpha_fac, s_hand=1, nrho=None, nth=None, nphi=None, tol=1e-8):
    """Orthonormal rows C (k x (nR+nZ)) of the interior Henneberg angle condition."""
    NFP = eq.NFP
    alpha = 0.5 * NFP * alpha_fac
    nrho = nrho or eq.L + 2
    nth = nth or 4 * eq.M + 8
    nphi = nphi or 4 * eq.N + 2 * int(np.ceil(abs(alpha) / NFP)) * 2 + 8
    rho = (np.arange(nrho) + 0.5) / nrho  # interior points
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    phis = np.linspace(0, 2 * np.pi / NFP, nphi, endpoint=False)
    g = LinearGrid(rho=rho, theta=th, zeta=phis, NFP=NFP)
    BR = np.asarray(eq.R_basis.evaluate(g.nodes))
    BZ = np.asarray(eq.Z_basis.evaluate(g.nodes))
    ph = g.nodes[:, 2]
    rows = np.hstack([-np.sin(alpha * ph)[:, None] * BR, np.cos(alpha * ph)[:, None] * BZ])
    # project out span{1, sin(theta - a phi)} in theta at each (rho, phi)
    rows = rows.reshape(nphi, nrho, nth, -1)
    out = []
    for j, p in enumerate(phis):
        Bm = np.stack([np.ones(nth), np.sin(th - s_hand * alpha * p)], 1)
        Bm, _ = np.linalg.qr(Bm)
        P = np.eye(nth) - Bm @ Bm.T
        for i in range(nrho):
            out.append(P @ rows[j, i])
    C = np.concatenate(out, 0)
    _, s, vt = np.linalg.svd(C, full_matrices=False)
    V = vt[s > tol * s[0]]
    # boundary rows (rho=1) for R and Z
    gb = LinearGrid(rho=1.0, theta=th, zeta=phis, NFP=NFP)
    bR = np.asarray(eq.R_basis.evaluate(gb.nodes))
    bZ = np.asarray(eq.Z_basis.evaluate(gb.nodes))
    Bb = np.block([[bR, np.zeros((bR.shape[0], bZ.shape[1]))], [np.zeros((bZ.shape[0], bR.shape[1])), bZ]])
    _, sb, vbt = np.linalg.svd(Bb, full_matrices=False)
    Qb = vbt[sb > 1e-10 * sb[0]]
    V = V - (V @ Qb.T) @ Qb
    _, s2, vt2 = np.linalg.svd(V, full_matrices=False)
    keep = s2 > 1e-6
    return vt2[keep], dict(rank_raw=int((s > tol * s[0]).sum()), rank=int(keep.sum()), nbnd=len(Qb), s_raw=s, s_proj=s2)


def gauge_dirs(eq, nrho=None, nth=None, nphi=None):
    """(R_lmn, Z_lmn) directions of theta -> theta + omega, omega = (1 - rho^2) * lambda basis."""
    NFP = eq.NFP
    nrho = nrho or eq.L + 2
    nth = nth or 2 * eq.M + 4
    nphi = nphi or 2 * eq.N + 3
    rho = (np.arange(nrho) + 0.5) / nrho
    g = LinearGrid(rho=rho, theta=np.linspace(0, 2 * np.pi, nth, endpoint=False),
                   zeta=np.linspace(0, 2 * np.pi / NFP, nphi, endpoint=False), NFP=NFP)
    d = eq.compute(["R_t", "Z_t"], grid=g)
    Om = (1 - g.nodes[:, 0] ** 2)[:, None] * np.asarray(eq.L_basis.evaluate(g.nodes))
    BR = np.asarray(eq.R_basis.evaluate(g.nodes))
    BZ = np.asarray(eq.Z_basis.evaluate(g.nodes))
    GR = np.linalg.lstsq(BR, np.asarray(d["R_t"])[:, None] * Om, rcond=None)[0]
    GZ = np.linalg.lstsq(BZ, np.asarray(d["Z_t"])[:, None] * Om, rcond=None)[0]
    return np.vstack([GR, GZ])


def transversal_rows(C, G, tol=1e-8):
    """Rows of span(C) that act on the gauge directions G (drops rows that only see physics)."""
    u, s, _ = np.linalg.svd(C @ G, full_matrices=False)
    k = int((s > tol * s[0]).sum())
    Ct = u[:, :k].T @ C
    _, s2, vt = np.linalg.svd(Ct, full_matrices=False)
    return vt[: k], k


def project_boundary_exact(surf, alpha_fac, s_hand=1, nth=None, nphi=None):
    """Smallest change of the boundary coefficients that makes it exactly Henneberg at its resolution."""
    NFP = surf.NFP
    alpha = 0.5 * NFP * alpha_fac
    nth = nth or 4 * surf.M + 8
    nphi = nphi or 4 * surf.N + 2 * int(np.ceil(abs(alpha) / NFP)) * 2 + 8
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    phis = np.linspace(0, 2 * np.pi / NFP, nphi, endpoint=False)
    g = LinearGrid(theta=th, zeta=phis, NFP=NFP)
    BR = np.asarray(surf.R_basis.evaluate(g.nodes))
    BZ = np.asarray(surf.Z_basis.evaluate(g.nodes))
    ph = g.nodes[:, 2]
    rows = np.hstack([-np.sin(alpha * ph)[:, None] * BR, np.cos(alpha * ph)[:, None] * BZ]).reshape(nphi, nth, -1)
    out = []
    for j, p in enumerate(phis):
        Bm, _ = np.linalg.qr(np.stack([np.ones(nth), np.sin(th - s_hand * alpha * p)], 1))
        out.append((np.eye(nth) - Bm @ Bm.T) @ rows[j])
    C = np.concatenate(out, 0)
    x = np.concatenate([np.asarray(surf.R_lmn), np.asarray(surf.Z_lmn)])
    # keep the m=0,n=0 R mode (major radius) out of the projection weights: plain min-norm change
    dx = -np.linalg.lstsq(C, C @ x, rcond=1e-10)[0]
    new = surf.copy()
    nR = surf.R_basis.num_modes
    new.R_lmn = x[:nR] + dx[:nR]
    new.Z_lmn = x[nR:] + dx[nR:]
    return new
