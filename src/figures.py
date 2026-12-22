import json, pickle, __main__
from plotstyle import *
import run
from run import *

__main__.Monitor = run.Monitor
F = os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
mons = pickle.load(open(f"{OUT}/monitors.pkl", "rb"))
D = R["detectors"]
nm = list(D)
col = dict(zip(nm, (C["light"], C["grey"], C["gold"], C["orange"], C["blue"])))

r = simulate(T, 10001, "bearing friction", 1, T0, 0.8, RAMP)
h = simulate(T, 10001)
M = mons["cross-wheel network"]
P = mons["motor-model residuals"]
fig, ax = plt.subplots(3, 1, figsize=(7.2, 4.8), sharex=True)
t = np.arange(T)
i = per_second(r["X"][:, 4:8]).mean(1)
ax[0].plot(t, i[:, [0, 2, 3]], color=C["light"], lw=0.6)
ax[0].plot(t, i[:, 1], color=C["red"], lw=0.8)
ax[0].set(
    ylabel="motor current [A]",
    title="Raw currents: front-right wheel (red) and the other three (grey)",
)
z = ewma(per_second(M.d.z(r["X"])[:, :, 0]).mean(1), 30)
ax[1].plot(t, z[:, [0, 2, 3]], color=C["light"], lw=0.9)
ax[1].plot(t, z[:, 1], color=C["red"])
ax[1].set(
    ylabel="current residual [-]",
    title="After subtracting what the network expects from the other wheels",
)
s = M.score(r["X"])
ax[2].plot(t, s, color=C["blue"])
ax[2].axhline(M.th, color="k", ls=":", lw=0.8)
ax[2].text(5, M.th + 0.15, "alarm level", fontsize=8)
k = T0 + np.flatnonzero(s[T0:] > M.th)[0]
ax[2].plot(k, s[k], "o", color=C["red"])
ax[2].annotate(
    f"alarm at {100 * (k - T0) / RAMP:.0f} % of the wear",
    (k, s[k]),
    xytext=(12, -9),
    textcoords="offset points",
    fontsize=8,
)
ax[2].set(ylabel="alarm score [-]", xlabel="time [s]", title="Alarm score", xlim=(0, T))
[a.axvline(T0, color=C["green"], ls="--", lw=0.9) for a in ax]
ax[0].text(
    T0 + 8, ax[0].get_ylim()[1] * 0.86, "friction starts to grow", color=C["green"], fontsize=8
)
[letter(a, q) for a, q in zip(ax, "abc")]
fig.savefig(f"{F}/example.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 2.7))
A = np.array([[100 * D[k]["faults"][f]["detected"] for f in FAULTS] for k in nm])
im = ax.imshow(A, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for a in range(len(nm)):
    for b, f in enumerate(FAULTS):
        q = D[nm[a]]["faults"][f]
        ax.text(
            b,
            a,
            f"{A[a, b]:.0f}%"
            + (f"\n{q['delay_m']:.0f} m" if q["delay_m"] is not None and A[a, b] >= 50 else ""),
            ha="center",
            va="center",
            fontsize=7.5,
            color="w" if A[a, b] > 60 else "k",
        )
ax.set(
    yticks=range(len(nm)),
    yticklabels=[f"{k}\n({D[k]['false_per_km']:.2f} false / km)" for k in nm],
    xticks=range(len(FAULTS)),
    xticklabels=[f.replace(" ", "\n") for f in FAULTS],
    title="Faults detected, and median distance driven before the alarm",
)
[s.set_visible(False) for s in ax.spines.values()]
ax.tick_params(length=0)
fig.savefig(f"{F}/detection.png")
plt.close(fig)

E = json.load(open(f"{OUT}/prognosis_example.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
t = np.array(E["t"]) / 60
ax[0].plot(t, E["z"], ".", ms=1, color=C["light"])
ax[0].plot(t, E["x"], color=C["blue"])
ax[0].plot([0, T0 / 60, E["eol"] / 60], [0, 0, 1], color="k", ls="--", lw=1)
ax[0].set(
    xlabel="time [min]",
    ylabel="friction, fraction of limit [-]",
    title="Tracking the wear",
    ylim=(-0.6, 1.6),
)
ax[0].text(2, 1.3, "dots: 1 s residuals, blue: filter,\ndashed: truth", fontsize=8)
P_ = R["prognosis"]
q = [100 * float(k) for k in P_]
ax[1].plot(q, [100 * v["median_abs"] for v in P_.values()], "o-", color=C["blue"])
ax[1].plot(q, [100 * v["p90_abs"] for v in P_.values()], "s--", color=C["orange"])
ax[1].text(81, 11, "median", color=C["blue"], fontsize=8)
ax[1].text(81, 30, "90th pct.", color=C["orange"], fontsize=8)
ax[1].set(
    xlabel="wear elapsed [% of life]",
    ylabel="end-of-life error [% of life]",
    title="Prediction error, 30 runs",
    ylim=0,
    xlim=(27, 95),
)
[letter(a, s) for a, s in zip(ax, "ab")]
fig.savefig(f"{F}/prognosis.png")
