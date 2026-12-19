from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
  "font.family": "DejaVu Sans", "mathtext.fontset": "stix",
  "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11,
  "axes.spines.top": False, "axes.spines.right": False,
  "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out",
  "figure.facecolor": "white", "legend.frameon": False
})

colors = ["#3C6E9F", "#378D82", "#C45C42"]
names = ["Squared error", "Absolute error", "Huber error"]
gray = "#A0AAB4"
delta = 1.0
e = np.linspace(-2, 2, 1001)

losses = [
  e ** 2,
  np.abs(e),
  np.where(np.abs(e) <= delta, 0.5 * e ** 2, delta * np.abs(e) - 0.5 * delta ** 2)
]

fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.8), sharex=True, sharey="row")

for i, ax in enumerate(axs[0]):
  ax.plot(e, losses[i], c=colors[i], lw=1.8)
  ax.set_title(f"({chr(97+i)}) {names[i]}", loc="left", pad=10)
  ax.set(ylim=(-0.15, 4.3))

axs[1, 0].plot(e, 2 * e, c=colors[0], lw=1.8)

axs[1, 1].plot([-2, 0], [-1, -1], c=colors[1], lw=1.8)
axs[1, 1].plot([0, 2], [1, 1], c=colors[1], lw=1.8)
axs[1, 1].scatter([0, 0], [-1, 1], s=25, facecolors="white", edgecolors=colors[1], linewidths=1.2, zorder=4)

axs[1, 2].plot(e, np.clip(e, -delta, delta), c=colors[2], lw=1.8)

for ax in axs.flat:
  ax.axhline(0, c="#CDD3DA", lw=0.65, zorder=0)
  ax.set(xlim=(-2, 2), xticks=np.arange(-2, 3))

for ax in axs[1]:
  ax.set(ylim=(-4.3, 4.3), xlabel=r"$\varepsilon=\widehat{y}-y$")

for ax in axs[:, 2]:
  ax.axvline(-delta, c=gray, ls="--", lw=0.8, zorder=0)
  ax.axvline(delta, c=gray, ls="--", lw=0.8, zorder=0)

axs[0, 2].text(0.95, 0.92, r"$\delta=1$", transform=axs[0, 2].transAxes, ha="right", va="top")

axs[0, 0].set_ylabel(r"$\ell_y(\widehat{y})$")
axs[1, 0].set_ylabel(r"$\ell_y'(\widehat{y})$")

fig.subplots_adjust(left=0.09, right=0.97, bottom=0.11, top=0.92, wspace=0.22, hspace=0.18)
fig.savefig("fig_012.png", dpi=600, bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
