"""Proprioceptive data of a four-wheel rover with a passive averaging suspension, 10 Hz.

Channels: per wheel (FL FR RL RR) encoder speed, motor current, motor voltage; body accelerations (3),
rates (3), pitch, roll; suspension differential angle.  Faults enter the physics, not the signals.
"""

import numpy as np
from scipy.signal import lfilter

FS, R_W, LX, LY, HCG, MASS, GRAV = 10.0, 0.125, 0.45, 0.40, 0.35, 60.0, 9.81
GEAR, KT, RM, TF0, BV, JM = 100.0, 0.035, 0.9, 0.010, 3.0e-5, 4e-5  # motor side
SGN_F, SGN_L = np.array([1, 1, -1, -1.0]), np.array([1, -1, 1, -1.0])  # front/rear, left/right
FAULTS = [
    "bearing friction",
    "magnet loss",
    "winding resistance",
    "stuck wheel",
    "damaged grousers",
    "seized suspension",
    "encoder dropout",
]
GRADUAL = {"bearing friction", "magnet loss", "winding resistance"}
CH = [f"{s}_{w}" for s in ("speed", "current", "voltage") for w in ("FL", "FR", "RL", "RR")] + [
    "ax",
    "ay",
    "az",
    "p",
    "q",
    "r",
    "pitch",
    "roll",
    "diff",
]


def ou(n, tau, rng):
    a = np.exp(-1 / (tau * FS))
    return lfilter([np.sqrt(1 - a * a)], [1, -a], rng.normal(size=n))


def simulate(T, seed, fault=None, wheel=None, t0=None, sev=1.0, ramp=None):
    """T seconds of driving.  fault starts at t0; gradual faults grow linearly to full severity over ramp."""
    rng = np.random.default_rng(seed)
    n = int(T * FS)
    t = np.arange(n) / FS
    v = np.clip(0.45 + 0.25 * ou(n, 40, rng), 0.1, 1.0)
    v = lfilter([0.1], [1, -0.9], v, zi=[0.9 * v[0]])[0]
    s = np.cumsum(v) / FS
    grid = np.arange(0, s[-1] + 3, 0.02)
    m = len(grid)
    w = lambda L: np.exp(-0.02 / L)

    def field(L, a):
        k = w(L)
        return a * lfilter([np.sqrt(1 - k * k)], [1, -k], rng.normal(size=m))

    slope, cross = np.radians(np.clip(field(25, 5.0) + 1, -14, 14)), np.radians(
        np.clip(field(20, 4.0), -12, 12)
    )
    rough = np.exp(field(30, 0.5))
    sand = 1 / (1 + np.exp(-(field(12, 1.0) - 1.0) / 0.12))  # sand patches
    prof = [rough * (field(0.35, 0.012) + field(0.1, 0.004)) for _ in range(2)]
    for p in prof:  # rocks under one track
        for x in rng.uniform(0, grid[-1], rng.poisson(grid[-1] / 12)):
            p += rng.uniform(0.02, 0.07) * np.exp(-(((grid - x) / rng.uniform(0.05, 0.12)) ** 2))
    at = lambda f, off=0.0: np.interp(s + off, grid, f)
    h = np.stack([at(prof[0], LX), at(prof[1], LX), at(prof[0], -LX), at(prof[1], -LX)], 1)
    a, c, sd = at(slope), at(cross), at(sand)
    f = np.zeros(n)
    if fault:
        k0 = int(t0 * FS)
        f[k0:] = np.clip((t[k0:] - t0) / ramp, 0, 1) if fault in GRADUAL else 1.0
        f *= sev
    pitch = a + (h @ SGN_F) / (4 * LX)
    roll = c + (h @ SGN_L) / (4 * LY)
    warp = (h @ (SGN_F * SGN_L)) / 4
    seized = f if fault == "seized suspension" else np.zeros(n)
    diff = warp / LX * (1 - 0.92 * seized)
    W = MASS * GRAV
    N = (
        W / 4 * (np.cos(a) * np.cos(c))[:, None]
        - np.outer(W * HCG * np.sin(a) / (4 * LX), SGN_F)
        - np.outer(W * HCG * np.sin(c) / (4 * LY), SGN_L)
    )
    N = np.clip(N + np.outer(seized * warp * 9000, SGN_F * SGN_L), 4, None)
    roll_res = (0.055 + 0.13 * sd)[:, None] + 1.6 * np.gradient(h, axis=0) * FS / v[:, None].clip(
        0.1
    ) * 0.35  # soil + climbing over bumps
    drive = N * (np.sin(a)[:, None] + np.clip(roll_res, -0.25, 0.9))
    if fault == "stuck wheel":
        drag = 0.55 * N[:, wheel] * f
        drive += np.outer(drag / 3, np.arange(4) != wheel)
        drive[:, wheel] *= 1 - f
    mu = drive / N
    slip = np.clip(0.03 + (0.35 + 0.9 * sd)[:, None] * np.clip(mu, 0, None) ** 1.3, 0, 0.9)
    om = v[:, None] / R_W / (1 - slip) * (1 + 0.004 * rng.normal(size=(n, 4)))
    tq = drive * R_W * (1 + 0.06 * rng.normal(size=(n, 4)))
    if fault == "stuck wheel":
        om[:, wheel] *= 1 - 0.97 * f
        tq[:, wheel] += 9.0 * f
    if fault == "damaged grousers":
        ph = np.cumsum(om[:, wheel]) / FS
        tq[:, wheel] *= 1 + 0.55 * f * np.clip(np.cos(ph), -1, 1)
        tq[:, wheel] += 1.3 * f * np.cos(ph)
    omm = om * GEAR
    fr, kt, rm = np.full((n, 4), TF0), np.full((n, 4), KT), np.full((n, 4), RM)
    if fault == "bearing friction":
        fr[:, wheel] += 0.030 * f
    if fault == "magnet loss":
        kt[:, wheel] *= 1 - 0.28 * f
    if fault == "winding resistance":
        rm[:, wheel] *= 1 + 1.2 * f
    fr = fr * (
        1 + 0.10 * np.stack([ou(n, 200, rng) for _ in range(4)], 1)
    )  # temperature drift, healthy
    i = (tq / (0.85 * GEAR) + fr + BV * omm + JM * np.gradient(omm, axis=0) * FS) / kt
    V = rm * i + kt * omm
    i = i + 0.03 * rng.normal(size=(n, 4))
    V = V + 0.12 * rng.normal(size=(n, 4))
    enc = om + 0.02 * rng.normal(size=(n, 4))
    if fault == "encoder dropout":
        enc[:, wheel] = np.where((f > 0) & (rng.random(n) < 0.12), 0.0, enc[:, wheel])
    vib = np.abs(np.gradient(h, axis=0)).sum(1) * FS
    acc = np.stack(
        [
            np.gradient(v) * FS + GRAV * np.sin(pitch),
            GRAV * np.sin(roll),
            GRAV * np.cos(pitch) * np.cos(roll),
        ],
        1,
    )
    acc = acc + (0.05 + 1.2 * vib * (1 + 1.5 * seized))[:, None] * rng.normal(size=(n, 3)) * [
        0.7,
        0.7,
        1.0,
    ]
    yaw = 0.06 * ou(n, 8, rng)
    if fault == "stuck wheel":
        yaw = yaw + 0.07 * f * SGN_L[wheel]
    gyro = np.stack([np.gradient(roll) * FS, np.gradient(pitch) * FS, yaw], 1) + 0.01 * rng.normal(
        size=(n, 3)
    )
    X = np.concatenate(
        [
            enc,
            i,
            V,
            acc,
            gyro,
            (pitch + 0.004 * rng.normal(size=n))[:, None],
            (roll + 0.004 * rng.normal(size=n))[:, None],
            (diff + 0.002 * rng.normal(size=n))[:, None],
        ],
        1,
    )
    return dict(X=X.astype(np.float32), t=t, s=s, f=f, sand=sd, slope=a, v=v)
