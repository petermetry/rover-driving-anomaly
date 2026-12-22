"""Anomaly detectors trained on healthy driving only.  All return one score per second (causal)."""

import numpy as np, torch, torch.nn as nn
from sklearn.ensemble import IsolationForest
from rover_sim import *

torch.set_num_threads(2)
WIN = 32  # 3.2 s
# channel order seen from wheel k: self, same side, same axle, diagonal; mirrored so that every wheel looks like FL
PERM = {0: [0, 2, 1, 3], 1: [1, 3, 0, 2], 2: [2, 0, 3, 1], 3: [3, 1, 2, 0]}
MIR = {k: (SGN_F[k], SGN_L[k]) for k in range(4)}


def wheel_view(X, k):
    """Inputs for the model of wheel k: the other three wheels, its own speed, body motion.  Targets: own current, voltage, speed ratio."""
    e, i, v, b = X[:, :4], X[:, 4:8], X[:, 8:12], X[:, 12:]
    p = PERM[k]
    sf, sl = MIR[k]
    o = p[1:]
    body = b * np.array([sf, sl, 1, sl, sf, sf * sl, sf, sl, sf * sl])
    inp = np.concatenate([e[:, o], i[:, o], v[:, o], e[:, [k]], body, np.full((len(X), 1), sf)], 1)
    med = np.median(e[:, o], 1)
    return inp.astype(np.float32), np.stack([i[:, k], v[:, k], e[:, k] - med, b[:, 8]], 1).astype(
        np.float32
    )


class Net(nn.Module):
    """Causal 1-D convolution, predicts mean and log-variance of the four targets."""

    def __init__(self, nin):
        super().__init__()
        c = 32
        self.f = nn.Sequential(
            nn.Conv1d(nin, c, 1),
            nn.ReLU(),
            nn.Conv1d(c, c, 3, dilation=1),
            nn.ReLU(),
            nn.Conv1d(c, c, 3, dilation=2),
            nn.ReLU(),
            nn.Conv1d(c, c, 3, dilation=4),
            nn.ReLU(),
            nn.Conv1d(c, 8, 1),
        )
        self.pad = 14

    def forward(self, x):
        y = self.f(nn.functional.pad(x, (self.pad, 0), mode="replicate"))
        return y[:, :4], y[:, 4:].clamp(-7, 5)


def per_second(z, n=10):
    m = len(z) // n
    return z[: m * n].reshape(m, n, *z.shape[1:])


class CrossWheel:
    """Learned healthy model: each wheel is predicted from the other three and the body.  Score = window-averaged squared z."""

    name = "cross-wheel network"

    def fit(self, runs, epochs=8, seed=0):
        torch.manual_seed(seed)
        I, T = [], []
        for r in runs:
            for k in range(4):
                a, b = wheel_view(r["X"], k)
                a = a.copy()
                a[:, 18] = 0.0  # hide the differential angle, it is a target
                m = len(a) // 128
                I.append(a[: m * 128].reshape(m, 128, -1))
                T.append(b[: m * 128].reshape(m, 128, -1))
        I, T = np.concatenate(I), np.concatenate(T)
        self.mi, self.si, self.mt, self.st = (
            I.mean((0, 1)),
            I.std((0, 1)) + 1e-6,
            T.mean((0, 1)),
            T.std((0, 1)),
        )
        I, T = (
            torch.tensor((I - self.mi) / self.si).transpose(1, 2),
            torch.tensor((T - self.mt) / self.st).transpose(1, 2),
        )
        self.net = Net(I.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), 2e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(epochs):
            L = 0
            for ix in torch.randperm(len(I)).split(64):
                m, lv = self.net(I[ix])
                l = (((m - T[ix]) ** 2 * torch.exp(-lv) + lv)[:, :, 14:]).mean()
                opt.zero_grad()
                l.backward()
                opt.step()
                L += l.item() * len(ix)
            sch.step()
            print("  epoch", ep, round(L / len(I), 3), flush=True)
        return self

    def z(self, X):
        out = []
        for k in range(4):
            a, b = wheel_view(X, k)
            a = a.copy()
            a[:, 18] = 0
            with torch.no_grad():
                m, lv = self.net(
                    torch.tensor((a - self.mi) / self.si)[None].transpose(1, 2).float()
                )
            z = ((b - self.mt) / self.st - m[0].numpy().T) * np.exp(-0.5 * lv[0].numpy().T)
            out.append(np.clip(z, -12, 12))
        return np.stack(out, 1)  # time, wheel, target

    def raw(self, X):
        """Per second: mean z (bias), spread and largest excursion, per wheel and target."""
        q = per_second(self.z(X))
        return np.concatenate([q.mean(1) * 3.16, (q**2).mean(1) - 1], -1)

    def features(self, X):
        return self.raw(X)


class Physics:
    """Motor equations with healthy constants: friction estimate, back-EMF residual and speed mismatch, per wheel."""

    name = "motor-model residuals"

    def fit(self, runs):
        return self

    def features(self, X):
        e, i, v = X[:, :4], X[:, 4:8], X[:, 8:12]
        r1 = v - RM * i - KT * GEAR * e  # voltage balance
        r2 = i - np.median(i, 1, keepdims=True)
        r3 = e - np.median(e, 1, keepdims=True)
        r4 = np.repeat(X[:, [20]], 4, 1)
        q = per_second(np.stack([r1, r2, r3, r4], -1))
        return np.concatenate([q.mean(1), q.std(1)], -1)


class Forest:
    """Isolation forest on per-second means and standard deviations of all channels."""

    name = "isolation forest"

    def f(self, X):
        q = per_second(X)
        return np.concatenate([q.mean(1), q.std(1)], 1)

    def fit(self, runs, seed=0):
        F = np.concatenate([self.f(r["X"]) for r in runs])
        self.m, self.s = F.mean(0), F.std(0) + 1e-6
        self.c = IsolationForest(
            n_estimators=200, max_samples=512, random_state=seed, n_jobs=2
        ).fit((F - self.m) / self.s)
        return self

    def score(self, X):
        return -self.c.score_samples((self.f(X) - self.m) / self.s)


class AutoEncoder:
    """Dense autoencoder on the same per-second features."""

    name = "autoencoder"
    f = Forest.f

    def fit(self, runs, seed=0, epochs=30):
        torch.manual_seed(seed)
        F = np.concatenate([self.f(r["X"]) for r in runs])
        self.m, self.s = F.mean(0), F.std(0) + 1e-6
        D = torch.tensor((F - self.m) / self.s, dtype=torch.float32)
        n = D.shape[1]
        self.net = nn.Sequential(
            nn.Linear(n, 48),
            nn.ReLU(),
            nn.Linear(48, 10),
            nn.ReLU(),
            nn.Linear(10, 48),
            nn.ReLU(),
            nn.Linear(48, n),
        )
        opt = torch.optim.Adam(self.net.parameters(), 2e-3)
        for ep in range(epochs):
            for ix in torch.randperm(len(D)).split(256):
                l = ((self.net(D[ix]) - D[ix]) ** 2).mean()
                opt.zero_grad()
                l.backward()
                opt.step()
        return self

    def score(self, X):
        D = torch.tensor((self.f(X) - self.m) / self.s, dtype=torch.float32)
        with torch.no_grad():
            return ((self.net(D) - D) ** 2).mean(1).numpy()


class CurrentLimit:
    name = "current limit"

    def fit(self, runs):
        return self

    def score(self, X):
        return per_second(X[:, 4:8]).mean(1).max(1)
