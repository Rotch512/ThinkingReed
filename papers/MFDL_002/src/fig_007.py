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
dark, gray = "#344054", "#A0AAB4"
names = ["Polynomial", "Gaussian", "Sigmoid", "Fourier"]
mu = np.linspace(-0.9, 0.9, 8)
rng = np.random.default_rng(42)

def truth(x):
  return 0.35 * x + 0.85 * np.exp(-0.5 * ((x + 0.48) / 0.12) ** 2) + 0.45 * np.tanh(8 * (x - 0.15)) + 0.25 * np.sin(4 * np.pi * x)

def features(x, method):
  if method == 0:
    B = x[:, None] ** np.arange(1, 9)
  elif method == 1:
    B = np.exp(-0.5 * ((x[:, None] - mu) / 0.20) ** 2)
  elif method == 2:
    B = 1 / (1 + np.exp(-(x[:, None] - mu) / 0.14))
  elif method == 3:
    B = np.column_stack([f(k * np.pi * x) for k in range(1, 5) for f in (np.sin, np.cos)])
  else:
    B = x[:, None]
  return np.column_stack((B, np.ones(x.size)))

x = np.linspace(-1, 1, 45)
y = truth(x) + rng.normal(0, 0.14, x.size)
xx = np.linspace(-1, 1, 600)
Phi = features(x, 4)
theta = np.linalg.lstsq(Phi, y, rcond=None)[0]
linear = features(xx, 4) @ theta
linear_mse = np.mean((Phi @ theta - y) ** 2)

fig, axs = plt.subplots(2, 2, figsize=(9.8, 7.2), sharex=True, sharey=True)
for i, ax in enumerate(axs.flat):
  Phi = features(x, i)
  theta = np.linalg.lstsq(Phi, y, rcond=None)[0]
  mse = np.mean((Phi @ theta - y) ** 2)
  ax.plot(xx, truth(xx), c=dark, ls="--", lw=1.2, zorder=2)
  ax.plot(xx, linear, c=gray, ls=":", lw=1.5, zorder=2)
  ax.plot(xx, features(xx, i) @ theta, c=colors[i], lw=1.9, zorder=4)
  ax.scatter(x, y, color=dark, s=18, edgecolor="white", lw=0.45, alpha=0.85, zorder=3)
  ax.text(0.04, 0.95, f"MSE = {mse:.4f}", transform=ax.transAxes, ha="left", va="top", color=colors[i], bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="none", alpha=0.85))
  ax.set(xlim=(-1, 1), xlabel=r"$x$", ylabel=r"$y$")
  ax.set_title(f"({chr(97+i)}) {names[i]}", loc="left", pad=10)
  ax.tick_params(labelbottom=True, labelleft=True)

handles = [
  Line2D([], [], c=dark, ls="--", lw=1.2, label="True function"),
  Line2D([], [], marker="o", c=dark, ls="none", markersize=4, label="Samples"),
  Line2D([], [], c=gray, ls=":", lw=1.5, label=f"Linear regression (MSE = {linear_mse:.4f})"),
  Line2D([], [], c=dark, lw=1.9, label="Basis regression")
]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=9, columnspacing=1.5)
fig.subplots_adjust(left=0.09, right=0.97, bottom=0.14, top=0.94, wspace=0.3, hspace=0.42)
fig.savefig(Path(__file__).resolve().parent / "fig_007.png", dpi=600, bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
