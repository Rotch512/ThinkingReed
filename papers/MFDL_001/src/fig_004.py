import matplotlib.pyplot as plt
import numpy as np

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

fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), dpi=300)
plt.subplots_adjust(wspace=0.25, left=0.08, right=0.96, bottom=0.22, top=0.88)

c0 = "#0072B2"
c1 = "#D55E00"
c_line = "#009E73"

ax = axes[0]
x0 = [0.8, 2.0]
y0 = [0.8, 1.2]
x1 = [1.0, 2.4]
y1 = [2.6, 3.2]

ax.scatter(x0, y0, color=c0, s=75, marker="o", label="Class -1", zorder=3)
ax.scatter(x1, y1, color=c1, s=75, marker="s", label="Class +1", zorder=3)

x_line = np.linspace(0, 4, 100)
y_line = 0.8 * x_line + 0.5
ax.plot(x_line, y_line, linestyle="--", color=c_line, linewidth=1.6, label="Decision boundary", zorder=2)

ax.set_title("(a) Linearly Separable", fontsize=11.5, fontweight="bold", pad=10)
ax.set_xlim(0, 4)
ax.set_ylim(0, 4)
ax.set_xticks([0, 1, 2, 3, 4])
ax.set_yticks([0, 1, 2, 3, 4])
ax.set_aspect("equal", adjustable="box")
ax.tick_params(labelsize=10, length=3.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9, handletextpad=0.4, columnspacing=1.2)

ax = axes[1]
xr0 = [1.0, 3.0]
yr0 = [1.0, 3.0]
xr1 = [1.0, 3.0]
yr1 = [3.0, 1.0]

ax.scatter(xr0, yr0, color=c0, s=75, marker="o", label="Class -1", zorder=3)
ax.scatter(xr1, yr1, color=c1, s=75, marker="s", label="Class +1", zorder=3)

ax.set_title("(b) Linearly Inseparable (XOR)", fontsize=11.5, fontweight="bold", pad=10)
ax.set_xlim(0, 4)
ax.set_ylim(0, 4)
ax.set_xticks([0, 1, 2, 3, 4])
ax.set_yticks([0, 1, 2, 3, 4])
ax.set_aspect("equal", adjustable="box")
ax.tick_params(labelsize=10, length=3.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9, handletextpad=0.4, columnspacing=1.5)

plt.savefig("fig_004.png")
