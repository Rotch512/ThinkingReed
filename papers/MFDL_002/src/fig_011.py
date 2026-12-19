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

blue, red, gray = "#0072B2", "#D55E00", "#B0B0B0"
s = 0.8
rng = np.random.default_rng(23)

def model(x):
  return 0.8 * x + 0.5

def density(e):
  return np.exp(-0.5 * (e / s) ** 2) / (np.sqrt(2 * np.pi) * s)

def nll(e):
  return 0.5 * (e / s) ** 2 + np.log(np.sqrt(2 * np.pi) * s)

x = np.linspace(-3, 3, 31)
y = model(x) + rng.normal(0, s, x.size)
xx = np.linspace(-3.2, 3.2, 400)
e = np.linspace(-2.8, 2.8, 600)

x0 = 0
e0 = 1.2
y_hat = model(x0)
y0 = y_hat + e0
y[x.size // 2] = y0

fig, axs = plt.subplots(1, 3, figsize=(11.2, 3.5))

ax = axs[0]
ax.plot(xx, model(xx), c=blue, lw=1.8, zorder=2)
ax.scatter(x, y, c=gray, s=18, edgecolors="white", linewidths=0.5, zorder=3)
ax.scatter(x0, y0, c=red, s=38, edgecolors="white", linewidths=0.7, zorder=5)
ax.scatter(x0, y_hat, s=38, facecolors="white", edgecolors=red, linewidths=1.2, zorder=5)

ax.annotate(
  "", xy=(x0, y0), xytext=(x0, y_hat),
  arrowprops=dict(arrowstyle="<->", color=red, lw=1.3, shrinkA=4, shrinkB=4)
)
ax.text(x0 + 0.16, (y0 + y_hat) / 2, r"$\varepsilon$", c=red, va="center")
ax.annotate(r"$y$", (x0, y0), xytext=(-9, 8), textcoords="offset points", color=red)
ax.annotate(r"$\widehat{y}$", (x0, y_hat), xytext=(7, -15), textcoords="offset points", color=red)
ax.text(-2.9, 3.6, r"$\widehat{y}=\mathfrak{m}(x;\boldsymbol{\theta})$", c=blue, va="top")

ax.set(xlim=(-3.2, 3.2), ylim=(-3.1, 4.0), xlabel=r"$x$", ylabel=r"$y$")
ax.set_title("(a) Regression residual", loc="left", pad=10)

ax = axs[1]
ax.plot(e, density(e), c=blue, lw=1.8, zorder=3)
ax.fill_between(e, 0, density(e), color=blue, alpha=0.08)
ax.vlines(e0, 0, density(e0), color=red, ls="--", lw=1.1)
ax.scatter(e0, density(e0), c=red, s=38, edgecolors="white", linewidths=0.7, zorder=4)
ax.text(e0 + 0.15, density(e0) + 0.025, r"$p(\varepsilon)$", c=red, va="bottom")
ax.text(0.96, 0.93, fr"$s={s:g}$", transform=ax.transAxes, ha="right", va="top")

ax.set(xlim=(-2.8, 2.8), ylim=(0, 0.56), xlabel=r"$\varepsilon=y-\widehat{y}$", ylabel=r"$p(\varepsilon)$")
ax.set_title("(b) Gaussian noise", loc="left", pad=10)

ax = axs[2]
ax.plot(e, nll(e), c=blue, lw=1.8, zorder=3)
ax.vlines(e0, 0, nll(e0), color=red, ls="--", lw=1.1)
ax.scatter(e0, nll(e0), c=red, s=38, edgecolors="white", linewidths=0.7, zorder=4)
ax.text(e0 + 0.15, nll(e0) - 0.1, r"$-\ln p(\varepsilon)$", c=red, va="top")
ax.text(
  0.5, 0.93, r"$\dfrac{\varepsilon^2}{2s^2}+\ln(\sqrt{2\pi}s)$",
  transform=ax.transAxes, ha="center", va="top"
)

ax.set(xlim=(-2.8, 2.8), ylim=(0, 7.2), xlabel=r"$\varepsilon=y-\widehat{y}$", ylabel=r"$-\ln p(\varepsilon)$")
ax.set_title("(c) Negative log-likelihood", loc="left", pad=10)

fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.87, wspace=0.42)
fig.savefig("fig_011.png", dpi=600, bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
