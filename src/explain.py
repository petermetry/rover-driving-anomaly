"""What the network predicts, and the fingerprint that each fault leaves in its residuals.  Writes ../figures/prediction.png and fingerprints.png."""

import pickle, sys, __main__
from plotstyle import *
import run
from run import *

__main__.Monitor = run.Monitor
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
D = pickle.load(open(f"{OUT}/monitors.pkl", "rb"))["cross-wheel network"].d


def predicted_current(X, k):
    """Mean and standard deviation of the motor current of wheel k, in ampere, from the other wheels."""
    a, b = wheel_view(X, k)
    a[:, 18] = 0
    with torch.no_grad():
        m, lv = D.net(torch.tensor((a - D.mi) / D.si)[None].transpose(1, 2).float())
    return m[0, 0].numpy() * D.st[0] + D.mt[0], np.exp(0.5 * lv[0, 0].numpy()) * D.st[0]


fig, ax = plt.subplots(3, 1, figsize=(7.2, 4.6), sharex=True, height_ratios=(0.7, 1, 1))
k0 = slice(9000, 10200)
runs = {
    "healthy": simulate(1500, 10001),
    "worn bearing": simulate(1500, 10001, "bearing friction", 1, 0, 1.0, 1),
}
r = runs["healthy"]
t = np.arange(1200) / 10
ax[0].plot(t, np.degrees(r["slope"][k0]), color="k", lw=1)
ax[0].fill_between(t, -12, 12, where=r["sand"][k0] > 0.5, color=C["gold"], alpha=0.25, lw=0)
ax[0].set(ylabel="slope [deg]", title="The ground: slope, and sand (shaded)", ylim=(-12, 12))
for a, (n, r) in zip(ax[1:], runs.items()):
    m, s = predicted_current(r["X"], 1)
    y = r["X"][k0, 5]
    a.fill_between(t, m[k0] - 2 * s[k0], m[k0] + 2 * s[k0], color=C["blue"], alpha=0.25, lw=0)
    a.plot(t, y, color=C["red"], lw=0.7)
    q = np.abs(y - m[k0]) < 2 * s[k0]
    a.set(
        ylabel="current [A]",
        title={
            "healthy": "Healthy front-right wheel",
            "worn bearing": "Same drive with a worn bearing",
        }[n]
        + f": {100 * q.mean():.0f} % of the measurements inside the band",
    )
    print(n, "inside 2 sigma", q.mean().round(3), "mean residual A", (y - m[k0]).mean().round(3))
ax[2].text(
    0.5,
    ax[2].get_ylim()[0] + 0.25,
    "red: measured, blue: what the other three wheels suggest, two standard deviations",
    fontsize=8,
)
ax[2].set(xlabel="time [s]", xlim=(0, 120))
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/prediction.png")
plt.close(fig)

# mean residual of every wheel in the last five minutes, fault at full severity in the front-right wheel
TG, W_ = ["current", "voltage", "speed", "suspension"], [
    "front left",
    "front right",
    "rear left",
    "rear right",
]
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True, sharey=True)
ax = ax.ravel()
for a, f in zip(ax, [None] + FAULTS):
    Z = []
    for q in range(6):
        r = simulate(1200, 30000 + q, f, 1, 300, 1.0, 300) if f else simulate(1200, 30000 + q)
        z = D.z(r["X"])[-3000:]
        Z.append(np.sqrt((z**2).mean(0)))
    Z = np.mean(Z, 0)
    im = a.imshow(np.log2(np.clip(Z, 0.1, 11.3)), cmap="RdBu_r", vmin=-3.3, vmax=3.3, aspect="auto")
    for i in range(4):
        for j in range(4):
            a.text(
                j,
                i,
                f"{Z[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="w" if abs(np.log2(Z[i, j])) > 1.9 else "k",
            )
    a.set_title(f or "healthy", fontsize=8.5)
    a.set(xticks=range(4), yticks=range(4), xticklabels=TG, yticklabels=W_)
    a.tick_params(axis="x", rotation=50, length=0)
    a.tick_params(axis="y", length=0)
    [s.set_visible(False) for s in a.spines.values()]
    print(f, Z.round(2).tolist())
fig.colorbar(
    im,
    ax=ax,
    label="typical size of the residual\\n(healthy: 1)".replace("\\n", "\n"),
    ticks=[-3, -2, -1, 0, 1, 2, 3],
    format=lambda v, _: f"{2.0**v:g}",
    shrink=0.9,
)
fig.savefig(f"{F}/fingerprints.png")
