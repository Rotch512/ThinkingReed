from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
  "font.family": "DejaVu Sans", "mathtext.fontset": "stix",
  "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11,
  "axes.spines.top": False, "axes.spines.right": False,
  "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out",
  "figure.facecolor": "white", "legend.frameon": False
})

colors = ["#3C6E9F", "#378D82", "#8064A2", "#C45C42"]
x = np.linspace(-1, 1, 600)
j = np.arange(1, 5)
mu = np.linspace(-0.9, 0.9, 4)

basis = [
  x[:, None] ** j,
  np.exp(-0.5 * ((x[:, None] - mu) / 0.20) ** 2),
  1 / (1 + np.exp(-(x[:, None] - mu) / 0.14)),
  np.column_stack([f(k * np.pi * x) for k in range(1, 3) for f in (np.sin, np.cos)])
]
names = ["Polynomial", "Gaussian", "Sigmoid", "Fourier"]

fig, axs = plt.subplots(2, 2, figsize=(9.2, 6.8))
for i, ax in enumerate(axs.flat):
  for k in range(4):
    ax.plot(x, basis[i][:, k], color=colors[k], lw=1.6)
  ax.axhline(0, color="#CDD3DA", lw=0.65, zorder=0)
  ax.set(xlim=(-1, 1), xlabel=r"$x$", ylabel=r"$\phi_j(x)$")
  ax.set_title(f"({chr(97+i)}) {names[i]}", loc="left", pad=10)

fig.legend(
  handles=[Line2D([], [], color=c, lw=1.6, label=fr"$\phi_{k+1}$") for k, c in enumerate(colors)],
  loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4, columnspacing=1.3
)
fig.subplots_adjust(left=0.09, right=0.97, bottom=0.14, top=0.94, wspace=0.35, hspace=0.43)
fig.savefig(Path(__file__).resolve().parent / "fig_006.png", dpi=600, bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
