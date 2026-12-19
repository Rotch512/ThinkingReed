from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({
  "font.family": "DejaVu Sans",
  "mathtext.fontset": "stix",
  "font.size": 10,
  "axes.labelsize": 11,
  "axes.titlesize": 11,
  "axes.spines.top": False,
  "axes.spines.right": False,
  "axes.linewidth": 0.8,
  "xtick.direction": "out",
  "ytick.direction": "out",
  "legend.frameon": False,
  "figure.facecolor": "white",
  "axes.facecolor": "white",
  "savefig.facecolor": "white"
})

blue, teal, purple, red = "#3C6E9F", "#378D82", "#8064A2", "#C45C42"
gray, dark = "#A0AAB4", "#344054"
colors = [blue, teal, purple, red]
rates = [0.04, 0.08, 0.10, 0.12]
names = ["Monotonic", "Oscillatory", "Non-convergent", "Divergent"]

rng = np.random.default_rng(0)
x = np.arange(-5, 6, dtype=float)
y = 2 * x + 1 + rng.normal(0, 3.8, x.size)
Phi = np.column_stack((x, np.ones_like(x)))
theta_star = np.linalg.lstsq(Phi, y, rcond=None)[0]
w_star, b_star = theta_star
A = 2 * Phi.T @ Phi / x.size
d = 2 * Phi.T @ y / x.size
loss_star = np.mean((Phi @ theta_star - y) ** 2)
theta0 = np.zeros(2)
out = Path(__file__).resolve().parent

def loss(theta):
  return np.mean((theta @ Phi.T - y) ** 2, axis=-1)

def descent(eta, steps=40):
  path = np.empty((steps + 1, 2))
  path[0] = theta0
  for k in range(steps):
    path[k + 1] = path[k] - eta * (A @ path[k] - d)
  return path

def surface(wlim, blim):
  w = np.linspace(*wlim, 240)
  b = np.linspace(*blim, 240)
  W, B = np.meshgrid(w, b)
  L = loss(np.stack((W, B), axis=-1))
  return W, B, L

def save(fig, n):
  fig.savefig(out / f"fig_{n:03d}.png", dpi=600, bbox_inches="tight", pad_inches=0.10)
  plt.close(fig)

def contour(ax, wlim, blim):
  W, B, L = surface(wlim, blim)
  levels = loss_star + np.geomspace(0.15, 2048, 38)
  contour_colors = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, len(levels)))
  ax.contour(W, B, L, levels=levels, colors=contour_colors, linewidths=0.7, alpha=0.62)
  ax.set(xlim=wlim, ylim=blim, xlabel=r"$w$", ylabel=r"$b$")
  ax.xaxis.set_major_locator(MaxNLocator(5))
  ax.yaxis.set_major_locator(MaxNLocator(5))
  ax.scatter(w_star, b_star, marker="*", s=140, c=red, edgecolors="white", linewidths=0.65, zorder=6)
  ax.scatter(*theta0, marker="s", s=40, facecolors="white", edgecolors=dark, linewidths=1.2, zorder=7)

def trajectory_legend(color=dark):
  return [
    Line2D([], [], marker="s", linestyle="none", markerfacecolor="white", markeredgecolor=dark, markeredgewidth=1.2, markersize=6, label="Initial parameters"),
    Line2D([], [], color=color, marker="o", markersize=3, linewidth=1.4, label="Iteration trajectory"),
    Line2D([], [], marker="*", linestyle="none", color=red, markersize=11, label="Optimal parameters")
  ]

paths = [descent(eta) for eta in rates]

fig, ax = plt.subplots(figsize=(5.5, 3.7), layout="constrained")
xx = np.linspace(-5.4, 5.4, 300)
w_a, b_a = 1.2, 0.5
w_b, b_b = 2.5, 1.8
ax.vlines(x, y, w_a * x + b_a, colors=gray, linestyles="dashed", linewidth=0.9, label="Residuals of model A")
ax.plot(xx, w_a * xx + b_a, c=blue, lw=1.8, label=r"Model A: $\hat{y}=1.2x+0.5$")
ax.plot(xx, w_b * xx + b_b, c=red, lw=1.8, label=r"Model B: $\hat{y}=2.5x+1.8$")
ax.scatter(x, y, s=37, c=dark, edgecolors="white", linewidths=0.6, label="Samples", zorder=4)
ax.set(xlabel=r"$x$", ylabel=r"$y$")
ax.legend(loc="upper left", fontsize=9)
save(fig, 1)

fig = plt.figure(figsize=(5.8, 4.6))
fig.subplots_adjust(left=0.01, right=0.84, bottom=0.04, top=0.96)
ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
wlim = (w_star - 2.8, w_star + 2.8)
blim = (b_star - 4.0, b_star + 4.0)
W, B, L = surface(wlim, blim)
ax.plot_surface(W, B, L, cmap="viridis", rcount=100, ccount=100, edgecolor="none", alpha=0.88, zorder=1)
ax.scatter(w_star, b_star, loss_star, c=red, marker="o", s=38, depthshade=False, edgecolors="white", linewidths=1.3, zorder=10)
ax.plot([w_star, w_star], [b_star, b_star], [loss_star, loss_star + 14], c=red, ls="--", lw=1.1, zorder=10)
ax.text(w_star, b_star, loss_star + 17, "Global minimum", fontsize=9, color=dark, ha="center", va="bottom", zorder=11, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
ax.set(xlabel=r"$w$", ylabel=r"$b$")
fig.text(0.94, 0.51, r"$\Lambda(w,b)$", rotation=90, va="center", ha="center", fontsize=11)
ax.view_init(elev=34, azim=-80)
ax.set_box_aspect((1.1, 1, 0.75))
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
  axis.pane.set_facecolor("white")
  axis.pane.set_edgecolor("#D6DCE0")
save(fig, 2)

fig, ax = plt.subplots(figsize=(5.5, 4.1), layout="constrained")
contour(ax, wlim, blim)
p = paths[0]
ax.plot(p[:, 0], p[:, 1], color=blue, lw=1.45, zorder=4)
marks = p[[0, 1, 2, 4, 8, 16, 32, 40]]
ax.scatter(marks[:, 0], marks[:, 1], s=14, color=blue, zorder=4)
ax.annotate(r"$k=1$", theta0, xytext=(4, -13), textcoords="offset points", fontsize=8)
ax.annotate(r"$\boldsymbol{\theta}^*$", (w_star, b_star), xytext=(7, 7), textcoords="offset points", color=red, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
legend = ax.legend(
  handles=trajectory_legend(blue), title=r"$\eta=0.04$", loc="upper right",
  fontsize=9, title_fontsize=10, labelcolor=dark, frameon=True, fancybox=True,
  framealpha=0.85, facecolor="white", edgecolor="#DDE2E8",
  borderpad=0.8, labelspacing=0.7, handletextpad=0.8
)
legend.get_frame().set_linewidth(0.6)
save(fig, 3)

fig, axs = plt.subplots(2, 2, figsize=(9.2, 7.0))
shown = [path[:6] for path in paths]
all_points = np.concatenate(shown)
wr = 1.25 * np.max(np.abs(np.concatenate(shown[:3])[:, 0] - w_star))
wr_div = 1.12 * np.max(np.abs(shown[3][:, 0] - w_star))
br = max(1.25, 1.25 * np.max(np.abs(all_points[:, 1] - b_star)))
for i, ax in enumerate(axs.flat):
  r = wr_div if i == 3 else wr
  contour(ax, (w_star - r, w_star + r), (b_star - br, b_star + br))
  p = shown[i]
  ax.plot(p[:, 0], p[:, 1], "-o", color=colors[i], lw=1.4, ms=4, zorder=4)
  ax.scatter(*p[-1], s=48, facecolor=colors[i], edgecolor="white", lw=0.7, zorder=5)
  ax.set_title(fr"({chr(97+i)}) $\eta={rates[i]:.2f}$ — {names[i]}", loc="left", color=dark, pad=10)
print(f"Critical learning rate: {2 / np.linalg.eigvalsh(A).max():.10f}")

handles = trajectory_legend()
handles.append(Line2D([], [], marker="o", linestyle="none", color=dark, markeredgecolor="white", markersize=7, label="Last displayed iterate"))
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.025), fontsize=9, columnspacing=1.8, labelcolor=dark)
fig.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.14, wspace=0.35, hspace=0.45)
save(fig, 4)

fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
k = np.arange(1, paths[0].shape[0] + 1)
for eta, color, path in zip(rates, colors, paths):
  label = fr"$\eta={eta:.2f}$"
  axs[0].semilogy(k, loss(path), c=color, lw=1.65, label=label)
  axs[1].semilogy(k, np.linalg.norm(path - theta_star, axis=1), c=color, lw=1.65, label=label)
axs[0].axhline(loss_star, color=gray, ls="--", lw=1.1, label="Minimum loss")
axs[0].set(xlabel="Iteration $k$", ylabel=r"$\Lambda(\boldsymbol{\theta}_k)$")
axs[1].set(xlabel="Iteration $k$", ylabel=r"$\|\boldsymbol{\theta}_k-\boldsymbol{\theta}^*\|_2$")
axs[0].set_title("(a) Empirical loss", pad=10)
axs[1].set_title("(b) Parameter error", pad=10)
for ax in axs:
  ax.grid(axis="y", color="#E5E9EC", lw=0.6)
  ax.set_axisbelow(True)
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=5, fontsize=9, columnspacing=1.8)
fig.subplots_adjust(left=0.09, right=0.97, top=0.90, bottom=0.24, wspace=0.38)
save(fig, 5)
