import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

plt.rcParams.update({
  "font.family": "DejaVu Sans",
  "mathtext.fontset": "stix",
  "font.size": 10,
  "figure.facecolor": "white",
  "axes.facecolor": "white",
  "savefig.facecolor": "white"
})

dark = "#344054"
blue = "#396A96"
teal = "#35887E"
purple = "#8572AD"
red = "#C26045"
gold = "#B18A36"
magenta = "#A34B78"
gray = "#98A2B3"

A = np.array([[1, 1], [1, 1]], dtype=float)
b = np.array([3, 1], dtype=float)

x_star = np.linalg.pinv(A) @ b
b_star = A @ x_star

x = x_star + np.array([1.6, -1.6])
t = np.linspace(-4, 4, 200)

fig, axs = plt.subplots(1, 2, figsize=(12, 5.8))

for ax in axs:
  ax.set_aspect("equal")
  ax.set_xlim(-0.65, 3.65)
  ax.set_ylim(-1.15, 3.15)
  ax.set_xticks([0, 1, 2, 3])
  ax.set_yticks([-1, 0, 1, 2, 3])
  ax.spines[["top", "right"]].set_visible(False)
  ax.spines[["left", "bottom"]].set_color(dark)
  ax.spines[["left", "bottom"]].set_linewidth(1)
  ax.tick_params(direction="out", length=3, width=0.8, colors=dark)
  ax.axhline(0, color=gray, linewidth=0.8, alpha=0.4, zorder=0)
  ax.axvline(0, color=gray, linewidth=0.8, alpha=0.4, zorder=0)
  ax.scatter(0, 0, s=22, color=dark, zorder=6)

axs[0].plot(t, t, color=teal, linewidth=2.2, zorder=1)
axs[0].plot([b_star[0], b[0]], [b_star[1], b[1]], color=gray, linewidth=1.8, linestyle="--", zorder=3)
axs[1].plot(t, 2 - t, color=purple, linewidth=2.2, zorder=1)

vectors = [[(b, blue), (b_star, red)], [(x, gold), (x_star, magenta)]]

for ax, pairs in zip(axs, vectors):
  for v, color in pairs:
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.2, mutation_scale=17, shrinkA=0, shrinkB=0), zorder=4)

for ax, v in zip(axs, [b_star, x_star]):
  ax.plot([v[0] - 0.16, v[0], v[0] + 0.16], [v[1] - 0.16, v[1] - 0.32, v[1] - 0.16], color=gray, linewidth=1.0, zorder=3)

axs[0].text(b[0] + 0.10, b[1], r"$\mathbf{b}$", color=blue, fontsize=15, ha="left", va="center")
axs[0].text(b_star[0] - 0.12, b_star[1] + 0.14, r"$\mathbf{b}^{*}$", color=red, fontsize=15, ha="right", va="bottom")

axs[1].text(1.35, -0.48, fr"$\|\mathbf{{x}}\|_2 \approx {np.linalg.norm(x):.2f}$", color=gold, fontsize=13, ha="center", va="top")
axs[1].text(0.48, 0.70, fr"$\|\mathbf{{x}}^{{*}}\|_2 \approx {np.linalg.norm(x_star):.2f}$", color=magenta, fontsize=13, ha="right", va="bottom")

axs[0].set_xlabel(r"$y_1$", color=dark, fontsize=12)
axs[0].set_ylabel(r"$y_2$", color=dark, fontsize=12)
axs[1].set_xlabel(r"$x_1$", color=dark, fontsize=12)
axs[1].set_ylabel(r"$x_2$", color=dark, fontsize=12)

axs[0].set_title(r"$\mathbf{(a)}$ Output space ($\mathbb{R}^m=\mathbb{R}^2$)", color=dark, fontsize=13, loc="left", pad=12)
axs[1].set_title(r"$\mathbf{(b)}$ Input space ($\mathbb{R}^n=\mathbb{R}^2$)", color=dark, fontsize=13, loc="left", pad=12)

handles = [
  Line2D([0], [0], color=teal, linewidth=2.2, label=r"$\operatorname{Im}\mathscr{A}\ (y_1=y_2)$"),
  Line2D([0], [0], color=blue, linewidth=2.2, label=r"$\mathbf{b}$"),
  Line2D([0], [0], color=red, linewidth=2.2, label=r"$\mathbf{b}^{*}=\mathbf{AA}^{\dagger}\mathbf{b}=(2,2)^{\mathrm{T}}$"),
  Line2D([0], [0], color=gray, linewidth=1.8, linestyle="--", label=r"Residual ($\mathbf{b}-\mathbf{b}^{*}$)"),
  Line2D([0], [0], color=purple, linewidth=2.2, label=r"$\{\mathbf{x}:\mathbf{Ax}=\mathbf{b}^{*}\}$"),
  Line2D([0], [0], color=gold, linewidth=2.2, label="Least-squares solution"),
  Line2D([0], [0], color=magenta, linewidth=2.2, label="Minimum-norm solution")
]

fig.legend(handles=handles[:4], loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=4, frameon=False, fontsize=11, handlelength=2.0, handletextpad=0.6, columnspacing=2.0, labelcolor=dark)
fig.legend(handles=handles[4:], loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=3, frameon=False, fontsize=11, handlelength=2.0, handletextpad=0.6, columnspacing=2.0, labelcolor=dark)

fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.21, wspace=0.18)

ax = fig.add_axes([0.32, 0.91, 0.36, 0.075])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_axis_off()

ax.text(0.13, 0.5, r"$\mathbf{A}=$", ha="right", va="center", color=dark, fontsize=16)
ax.text(0.24, 0.75, r"$1\quad 1$", ha="center", va="center", color=dark, fontsize=15)
ax.text(0.24, 0.25, r"$1\quad 1$", ha="center", va="center", color=dark, fontsize=15)

ax.plot([0.17, 0.15, 0.15, 0.17], [0.98, 0.98, 0.02, 0.02], color=dark, linewidth=1.2)
ax.plot([0.31, 0.33, 0.33, 0.31], [0.98, 0.98, 0.02, 0.02], color=dark, linewidth=1.2)

ax.text(0.47, 0.5, r"$\mathbf{b}=(3,1)^{\mathrm{T}}$", ha="left", va="center", color=dark, fontsize=16)

fig.savefig("fig_005.png", dpi=600, bbox_inches="tight", pad_inches=0.10)
plt.close(fig)
