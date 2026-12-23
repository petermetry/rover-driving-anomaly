import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = dict(
    blue="#0B5FA5",
    orange="#C4520A",
    green="#1B7F5C",
    purple="#6B4C9A",
    grey="#7A7A7A",
    light="#B9BEC6",
    red="#A3182B",
    gold="#9A7200",
)
MK = ["o", "s", "^", "D", "v", "P"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1))]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "lines.markersize": 4,
        "image.interpolation": "nearest",
        "figure.constrained_layout.use": True,
    }
)


def letter(ax, s):
    ax.annotate(
        s,
        (0, 1),
        xycoords="axes fraction",
        xytext=(-26, 5),
        textcoords="offset points",
        fontweight="bold",
        fontsize=10,
    )


def noaxis(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def movie(path, fig, draw, n, fps=12, colors=96, dither="none", hold=1.5, width=None):
    """Call draw(i) for i = 0..n-1 and write the frames to an animated GIF with ffmpeg; the last frame stays for `hold` seconds."""
    import subprocess

    fig.savefig(
        "/dev/null", format="png", bbox_inches=None
    )  # settle the layout once, then freeze it
    fig.set_layout_engine("none")
    pipe = None
    for i in range(n):
        draw(i)
        fig.canvas.draw()
        a = memoryview(fig.canvas.buffer_rgba())
        if pipe is None:
            h, w = a.shape[:2]
            scale = f"scale={width}:-1:flags=lanczos," if width else ""
            vf = f"{scale}tpad=stop_mode=clone:stop_duration={hold},split[a][b];[a]palettegen=max_colors={colors}:stats_mode=full[p];[b][p]paletteuse=dither={dither}:diff_mode=rectangle"
            cmd = f"ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgba -s {w}x{h} -r {fps} -i -".split()
            pipe = subprocess.Popen(cmd + ["-filter_complex", vf, path], stdin=subprocess.PIPE)
        pipe.stdin.write(a)
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")
