import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
  "font.family": "sans-serif",
  "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
  "mathtext.fontset": "stix",
  "axes.linewidth": 0.8,
  "xtick.major.width": 0.8,
  "ytick.major.width": 0.8,
  "xtick.direction": "in",
  "ytick.direction": "in",
  "xtick.top": True,
  "ytick.right": True,
  "legend.frameon": False
})

x = np.linspace(-6, 6, 400)
sig = 1 / (1 + np.exp(-x))
sig_d = sig * (1 - sig)
th = np.tanh(x)
th_d = 1 - th ** 2

c_sig = "#0072B2"
c_sigd = "#56B4E9"
c_th = "#D55E00"
c_thd = "#E69F00"

fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), dpi=300)
plt.subplots_adjust(wspace=0.28, hspace=0.34, left=0.09, right=0.97, bottom=0.09, top=0.93)

ax = axes[0, 0]
ax.plot(x, sig, color=c_sig, linewidth=1.8, label=r"$S(x)$")
ax.axhline(1, color="0.72", linestyle=":", linewidth=0.9)
ax.axhline(0, color="0.72", linestyle=":", linewidth=0.9)
ax.set_title("(a) Sigmoid", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlim(-6, 6)
ax.set_ylim(-0.15, 1.15)
ax.set_ylabel(r"$S(x)$", fontsize=11)
ax.legend(loc="upper left", fontsize=10)

ax = axes[1, 0]
ax.plot(x, sig_d, color=c_sigd, linewidth=1.8, label=r"$S'(x)$")
ax.axhline(0.25, color="0.72", linestyle=":", linewidth=0.9)
ax.axhline(0, color="0.72", linestyle=":", linewidth=0.9)
ax.set_title("(b) Sigmoid derivative", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlim(-6, 6)
ax.set_ylim(-0.03, 0.30)
ax.set_xlabel(r"$x$", fontsize=11)
ax.set_ylabel(r"$S'(x)$", fontsize=11)
ax.legend(loc="upper right", fontsize=10)

ax = axes[0, 1]
ax.plot(x, th, color=c_th, linewidth=1.8, label=r"$\tanh(x)$")
ax.axhline(1, color="0.72", linestyle=":", linewidth=0.9)
ax.axhline(-1, color="0.72", linestyle=":", linewidth=0.9)
ax.axhline(0, color="0.72", linestyle=":", linewidth=0.9)
ax.set_title("(c) Hyperbolic tangent", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlim(-6, 6)
ax.set_ylim(-1.15, 1.15)
ax.set_ylabel(r"$\tanh(x)$", fontsize=11)
ax.legend(loc="upper left", fontsize=10)

ax = axes[1, 1]
ax.plot(x, th_d, color=c_thd, linewidth=1.8, label=r"$\tanh'(x)$")
ax.axhline(1, color="0.72", linestyle=":", linewidth=0.9)
ax.axhline(0, color="0.72", linestyle=":", linewidth=0.9)
ax.set_title("(d) Tanh derivative", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlim(-6, 6)
ax.set_ylim(-0.05, 1.1)
ax.set_xlabel(r"$x$", fontsize=11)
ax.set_ylabel(r"$\tanh'(x)$", fontsize=11)
ax.legend(loc="upper right", fontsize=10)

plt.savefig("fig_005.png")
