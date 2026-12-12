"""Pictures of creatures, for looking at before and after training (needs matplotlib).

uv run --with matplotlib experiments/019-walk/draw.py ...   or import strip()
"""

from __future__ import annotations

import numpy as np


def snap(h, i: int = 0) -> dict:
    """What's needed to draw creature i."""
    p, b = h.points(), h.body
    k = int(b.on[i].sum())
    return {
        "hip": np.stack([p["hip"][0][i, :k], p["hip"][1][i, :k]], 1),
        "knee": np.stack([p["knee"][0][i, :k], p["knee"][1][i, :k]], 1),
        "foot": np.stack([p["foot"][0][i, :k], p["foot"][1][i, :k]], 1),
        "head": np.array([p["head"][0][i], p["head"][1][i]]),
        "body": np.array([h.x[i], h.z[i]]),
        "tail": np.array([p["tail"][0][i], p["tail"][1][i]]),
        "down": h.down[i, :k] > 0,
        "x": float(h.x[i]),
    }


def strip(rows, path: str, titles=None, gap: float = 1.9) -> None:
    """Each row a list of snaps, drawn left to right at equal spacing."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = max(len(r) for r in rows)
    fig, ax = plt.subplots(len(rows), 1, figsize=(1.7 * n, 1.75 * len(rows)), squeeze=False)
    colors = ["#c2410c", "#1d4ed8", "#15803d", "#a16207"]
    for r, (row, a) in enumerate(zip(rows, ax[:, 0], strict=True)):
        for j, s in enumerate(row):
            off = j * gap - s["x"]
            for q in range(len(s["hip"])):
                xs = [s[k][q][0] + off for k in ("hip", "knee", "foot")]
                zs = [s[k][q][1] for k in ("hip", "knee", "foot")]
                a.plot(xs, zs, "-o", color=colors[q], lw=2.5, ms=3)
                if s["down"][q]:
                    a.plot(xs[-1], 0.0, "s", color=colors[q], ms=6)
            line = np.array([s[k] for k in ("tail", "body", "head")])
            a.plot(line[:, 0] + off, line[:, 1], "-", color="#444", lw=4)
            a.add_patch(plt.Circle((s["head"][0] + off, s["head"][1]), 0.13, color="#444"))
        a.axhline(0, color="#999", lw=1)
        a.set_xlim(-1.2, n * gap - 0.6)
        a.set_ylim(-0.1, 1.7)
        a.set_aspect("equal")
        a.axis("off")
        if titles:
            a.set_title(titles[r], fontsize=9, loc="left")
    fig.savefig(path, dpi=70, bbox_inches="tight")
    plt.close(fig)
