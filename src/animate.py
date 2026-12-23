"""A bearing that wears out during a drive, seen in raw currents and in the network's residual.  Writes ../figures/drive.gif."""

import pickle, sys, __main__
from plotstyle import *
import run
from run import *

__main__.Monitor = run.Monitor
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
M = pickle.load(open(f"{OUT}/monitors.pkl", "rb"))["cross-wheel network"]
r = simulate(T, 10001, "bearing friction", 1, T0, 0.8, RAMP)
cur = per_second(r["X"][:, 4:8]).mean(1)
z = ewma(per_second(M.d.z(r["X"])[:, :, 0]).mean(1), 30)
s = M.score(r["X"])
f, slope, sand, dist = [per_second(r[k]).mean(1) for k in ("f", "slope", "sand", "s")]
ka = T0 + np.flatnonzero(s[T0:] > M.th)[0]
STEP, N0 = 8, 1280
fig = plt.figure(figsize=(8.0, 4.4), dpi=100)
g = fig.add_gridspec(3, 2, width_ratios=(1, 1.7))
A, B = fig.add_subplot(g[:, 0]), [fig.add_subplot(g[i, 1]) for i in range(3)]
A.set(
    xlim=(-0.95, 0.95),
    ylim=(-1.25, 1.25),
    aspect="equal",
    title="Wheel colour: residual of the network",
)
noaxis(A)
rng = np.random.default_rng(0)
peb = np.c_[rng.uniform(-0.95, 0.95, 220), rng.uniform(0, 2.5, 220), rng.uniform(1, 9, 220)]
bg = A.axhspan(-1.25, 1.25, color="#E3DACB", lw=0, zorder=0)
dots = A.scatter(peb[:, 0], peb[:, 1], s=peb[:, 2], color="#B5A68C", lw=0, zorder=1)
A.add_patch(plt.Rectangle((-0.27, -0.42), 0.54, 0.84, fc="#F4F4F4", ec="k", lw=1, zorder=4))
A.add_patch(plt.Polygon([[-0.1, 0.22], [0.1, 0.22], [0, 0.37]], fc="#999", zorder=5))
P_ = [(-LY, LX), (LY, LX), (-LY, -LX), (LY, -LX)]
for x, y in P_:
    A.plot([0, x], [y * 0.6, y], color="#666", lw=3, zorder=2)
wh = [
    A.add_patch(plt.Rectangle((x - 0.075, y - 0.16), 0.15, 0.32, fc="w", ec="k", lw=1, zorder=3))
    for x, y in P_
]
[
    A.text(
        x + (0.12 if x > 0 else -0.12),
        y,
        n,
        ha="left" if x > 0 else "right",
        va="center",
        fontsize=8,
        zorder=6,
    )
    for (x, y), n in zip(P_, ("front left", "front right", "rear left", "rear right"))
]
tx = A.text(0, -1.2, "", ha="center", va="bottom", fontsize=8.5, zorder=6, linespacing=1.4)
al = A.text(0, 1.02, "", ha="center", fontsize=11, color=C["red"], fontweight="bold", zorder=6)
cm, nz = plt.get_cmap("RdBu_r"), plt.Normalize(-4, 4)
t = np.arange(T)
order = (0, 2, 3, 1)
l0 = [
    B[0].plot([], [], color=C["red"] if w == 1 else C["light"], lw=0.9 if w == 1 else 0.6)[0]
    for w in order
]
l1 = [
    B[1].plot([], [], color=C["red"] if w == 1 else C["light"], lw=1.4 if w == 1 else 0.9)[0]
    for w in order
]
l2 = B[2].plot([], [], color=C["blue"])[0]
B[0].set(ylim=(-1, 4.5), title="Motor currents [A], front right in red", xticklabels=[])
B[1].set(ylim=(-1.6, 4), title="Current minus what the other wheels suggest", xticklabels=[])
B[2].set(ylim=(0, 10), title="Alarm score", xlabel="time [s]")
B[2].axhline(M.th, color="k", ls=":", lw=0.8)
for b in B:
    b.set_xlim(0, N0)
    b.axvline(T0, color=C["green"], ls="--", lw=0.9)
B[0].text(T0 + 8, 3.7, "bearing starts to wear", color=C["green"], fontsize=8)


def draw(n):
    i = n * STEP
    [q.set_facecolor(cm(nz(z[i, w]))) for w, q in enumerate(wh)]
    dots.set_offsets(np.c_[peb[:, 0], 1.25 - (peb[:, 1] + dist[i] * 0.35) % 2.5])
    bg.set_facecolor("#EBCB8B" if sand[i] > 0.5 else "#E3DACB")
    tx.set_text(
        f"{dist[i]:.0f} m driven, slope {np.degrees(slope[i]):+.0f} deg, {'sand' if sand[i] > 0.5 else 'firm ground'}\nwear {100 * max(0, min(1, (i - T0) / RAMP)):.0f} %"
    )
    al.set_text("ALARM: front right" if i >= ka else "")
    for w, a, b in zip(order, l0, l1):
        a.set_data(t[: i + 1], cur[: i + 1, w])
        b.set_data(t[: i + 1], z[: i + 1, w])
    l2.set_data(t[: i + 1], s[: i + 1])


if __name__ == "__main__":
    print("alarm at", ka, "s, wear", round((ka - T0) / RAMP, 2))
    movie(f"{F}/drive.gif", fig, draw, N0 // STEP + 1, fps=12, colors=80)
