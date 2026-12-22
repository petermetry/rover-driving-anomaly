import json, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import lfilter
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from detectors import *

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
FAPR = 1 / 5.0  # tolerated false alarms per km


def ewma(x, tau):
    a = np.exp(-1 / tau)
    return (
        lfilter([1 - a], [1, -a], x, axis=0, zi=(x[:1] * 0 + 0) * 0 + a * x[:1] * 1.0)[0]
        if x.ndim > 1
        else lfilter([1 - a], [1, -a], x, zi=[a * x[0]])[0]
    )


class Monitor:
    """Turns per-second features into one alarm score: standardise on healthy data, smooth over two horizons, take the maximum."""

    def __init__(self, det):
        self.d, self.vec = det, hasattr(det, "features")

    def feats(self, X):
        F = self.d.features(X) if self.vec else self.d.score(X)[:, None]
        return F.reshape(len(F), -1)

    def calibrate(self, runs):
        F = [self.feats(r["X"]) for r in runs]
        A = np.concatenate(F)
        self.m, self.s = np.median(A, 0), A.std(0) + 1e-9
        self.sc = {}
        for tau in (3, 60):
            E = np.concatenate([ewma((f - self.m) / self.s, tau)[60:] for f in F])
            self.sc[tau] = np.quantile(np.abs(E) if self.vec else E, 0.999, 0) + 1e-9
        S = [self.score(r["X"]) for r in runs]
        km = sum(r["s"][-1] for r in runs) / 1000
        lo, hi = 0.2, 30.0  # threshold giving the tolerated alarm rate
        for _ in range(40):
            th = 0.5 * (lo + hi)
            n = sum(alarms(s, th) for s in S)
            if n / km > FAPR:
                lo = th
            else:
                hi = th
        self.th = hi
        return self

    def smooth(self, X):
        z = (self.feats(X) - self.m) / self.s
        return (
            np.maximum(np.abs(ewma(z, 3)) / self.sc[3], np.abs(ewma(z, 60)) / self.sc[60])
            if self.vec
            else np.maximum(ewma(z, 3) / self.sc[3], ewma(z, 60) / self.sc[60])
        )

    def score(self, X):
        return self.smooth(X).max(1)


def alarms(s, th, hold=60):
    n, k = 0, 60
    while k < len(s):
        if s[k] > th:
            n += 1
            k += hold
        k += 1
    return n


T, T0, RAMP = 1500, 500, 900


def cases(n, base):
    return [(f, j % 4, base + 1000 * i + j) for i, f in enumerate(FAULTS) for j in range(n)]


def sev(seed):
    return float(np.random.default_rng(seed + 5).uniform(0.6, 1.0))


if __name__ == "__main__":
    t = time.time()
    train = [simulate(1800, s) for s in range(16)]
    val = [simulate(1800, 100 + s) for s in range(40)]
    test = [simulate(1800, 200 + s) for s in range(40)]
    kmt = sum(r["s"][-1] for r in test) / 1000
    print("healthy test km", kmt)
    dets = [CurrentLimit(), Forest(), AutoEncoder(), Physics(), CrossWheel()]
    mons = {}
    for d in dets:
        d.fit(train)
        mons[d.name] = Monitor(d).calibrate(val)
        print(d.name, "threshold", mons[d.name].th, round(time.time() - t), flush=True)
    torch.save(mons["cross-wheel network"].d.net.state_dict(), f"{OUT}/cross_wheel.pt")
    R = {
        k: dict(false_per_km=sum(alarms(m.score(r["X"]), m.th) for r in test) / kmt, faults={})
        for k, m in mons.items()
    }
    H = {k: np.concatenate([m.score(r["X"])[60:] for r in test]) for k, m in mons.items()}
    keep = {}
    for f, w, s in cases(24, 10000):
        r = simulate(T, s, f, w, T0, sev(s), RAMP)
        d0 = r["s"][T0 * 10]
        for k, m in mons.items():
            Z = m.smooth(r["X"])
            sc = Z.max(1)
            e = R[k]["faults"].setdefault(
                f, dict(det=[], delay_s=[], delay_m=[], sev=[], wheel=[], auc=[], pre=[])
            )
            hit = np.flatnonzero(sc[T0:] > m.th)
            e["pre"].append(alarms(sc[:T0], m.th))
            ok = len(hit) > 0
            e["det"].append(ok)
            e["auc"].append(
                roc_auc_score(
                    np.r_[np.zeros(len(H[k])), np.ones(len(sc) - T0)], np.r_[H[k], sc[T0:]]
                )
            )
            if ok:
                h = T0 + hit[0]
                e["delay_s"].append(float(hit[0]))
                e["delay_m"].append(float(r["s"][min(h * 10, len(r["s"]) - 1)] - d0))
                e["sev"].append(float(r["f"][h * 10]))
                if m.vec and f != "seized suspension":
                    q = (
                        Z[h : h + 10]
                        .mean(0)
                        .reshape(4, -1)[:, : 3 if k.startswith("cross") else 99]
                        .max(1)
                        if k.startswith("motor")
                        else Z[h : h + 10].mean(0).reshape(4, 8)[:, [0, 1, 2, 4, 5, 6]].max(1)
                    )
                    e["wheel"].append(int(q.argmax()) == w)
    for k in R:
        for f, e in R[k]["faults"].items():
            R[k]["faults"][f] = dict(
                detected=float(np.mean(e["det"])),
                auc=float(np.mean(e["auc"])),
                delay_s=float(np.median(e["delay_s"])) if e["delay_s"] else None,
                delay_m=float(np.median(e["delay_m"])) if e["delay_m"] else None,
                severity=float(np.median(e["sev"])) if e["sev"] else None,
                wheel=float(np.mean(e["wheel"])) if e["wheel"] else None,
            )
    # fault type from the signature of the network residuals (trained on 12 other runs per fault)
    M = mons["cross-wheel network"]

    def sig(f, w, s):
        r = simulate(T, s, f, w, T0, sev(s), RAMP)
        z = ewma((M.feats(r["X"]) - M.m) / M.s, 30)[-60::20].reshape(-1, 4, 8)
        k = np.abs(z[:, :, [0, 1, 2, 4, 5, 6]]).max(2).argmax(1)
        return np.stack([np.r_[z[i, k[i]], np.abs(z[i]).mean(0)] for i in range(len(z))])

    def data(cs):
        S = [sig(*c) for c in cs]
        return np.arcsinh(np.concatenate(S)), np.concatenate(
            [[c[0]] * len(x) for c, x in zip(cs, S)]
        )

    A, a = data(cases(12, 50000))
    B, b = data(cases(12, 90000))
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(A, a)
    p = lr.predict(B)
    conf = [[float(np.mean(p[b == x] == y)) for y in FAULTS] for x in FAULTS]
    # prognosis of bearing friction from the network's current residual
    prog = {q: [] for q in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)}
    ex = None
    for j in range(30):
        ramp = float(np.random.default_rng(j).uniform(1800, 5400))
        r = simulate(T0 + ramp * 1.05, 70000 + j, "bearing friction", j % 4, T0, 1.0, ramp)
        z = per_second(M.d.z(r["X"])[:, j % 4, 0]).mean(1)
        lim = None
        tt = np.arange(len(z))
        x, P, tr = np.zeros(2), np.diag([1.0, 1e-4]), []
        scale = CAL if j else None
        if j == 0:  # residual per unit of friction, learned on separate runs
            c = []
            for u in range(8):
                q = simulate(1500, 60000 + u, "bearing friction", u % 4, 300, 1.0, 1)
                c.append(per_second(M.d.z(q["X"])[:, u % 4, 0]).mean(1)[320:].mean())
            CAL = float(np.mean(c))
        for i in range(len(z)):
            x = np.array([x[0] + x[1], x[1]])
            F = np.array([[1, 1], [0, 1]])
            P = F @ P @ F.T + np.diag([1e-7, 1e-12])
            S = P[0, 0] + 0.35**2
            K = P[:, 0] / S
            x = x + K * (z[i] / CAL - x[0])
            P = P - np.outer(K, P[0])
            tr.append((x[0], i + (1 - x[0]) / max(x[1], 1e-6)))
        tr = np.array(tr)
        eol = T0 + ramp
        for q in prog:
            i = int(T0 + q * ramp)
            prog[q].append((tr[i, 1] - eol) / ramp)
        if j == 3:
            ex = dict(
                t=tt.tolist(),
                z=(z / CAL).tolist(),
                x=tr[:, 0].tolist(),
                eol_pred=np.clip(tr[:, 1], 0, 2e4).tolist(),
                eol=eol,
                ramp=ramp,
            )
    P_ = {
        str(q): dict(
            median_abs=float(np.median(np.abs(v))), p90_abs=float(np.quantile(np.abs(v), 0.9))
        )
        for q, v in prog.items()
    }
    json.dump(
        dict(
            detectors=R,
            healthy_test_km=kmt,
            confusion=conf,
            faults=FAULTS,
            type_accuracy=float(np.mean(p == b)),
            prognosis=P_,
        ),
        open(f"{OUT}/results.json", "w"),
        indent=1,
    )
    json.dump(ex, open(f"{OUT}/prognosis_example.json", "w"))
    import pickle

    pickle.dump(mons, open(f"{OUT}/monitors.pkl", "wb"))
    for k, v in R.items():
        print(k, "false/km %.3f" % v["false_per_km"])
        [
            print("   %-20s" % f, {a: None if c is None else round(c, 2) for a, c in e.items()})
            for f, e in v["faults"].items()
        ]
    print("type acc", np.mean(p == b))
    print(np.round(conf, 2))
    print(P_, round(time.time() - t))
