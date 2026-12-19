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

complexity = np.linspace(0.2, 3.0, 400)
bayes_error = np.full_like(complexity, 0.25)
bias_sq = 1.65 / (complexity + 0.35)
variance = 0.08 * (complexity ** 2.1)
total_error = bayes_error + bias_sq + variance

opt_idx = np.argmin(total_error)
opt_x = complexity[opt_idx]
opt_y = total_error[opt_idx]

c_total = "#000000"
c_bias = "#D55E00"
c_var = "#0072B2"
c_bayes = "#56B4E9"
c_opt = "#E69F00"

fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=300)
plt.subplots_adjust(left=0.11, right=0.97, bottom=0.13, top=0.95)

ax.plot(complexity, total_error, color=c_total, linewidth=2.0, label="Total error")
ax.plot(complexity, bias_sq, color=c_bias, linewidth=1.8, linestyle="--", label=r"$\mathrm{Bias}^2$")
ax.plot(complexity, variance, color=c_var, linewidth=1.8, linestyle="-.", label="Variance")
ax.plot(complexity, bayes_error, color=c_bayes, linewidth=1.6, linestyle=":", label="Bayes error")

ax.axvline(opt_x, color=c_opt, linewidth=1.2, linestyle="--")
ax.scatter([opt_x], [opt_y], color=c_opt, zorder=5, s=30)
ax.annotate(
  "Optimal complexity",
  xy=(opt_x, opt_y),
  xytext=(opt_x + 0.35, opt_y + 0.65),
  arrowprops={"arrowstyle": "->", "color": c_opt, "lw": 1.1},
  fontsize=10,
  color=c_opt
)

ax.set_xlabel("Model complexity", fontsize=11)
ax.set_ylabel("Expected squared error", fontsize=11)
ax.set_xlim(0.2, 3.0)
ax.set_ylim(0.0, 4.2)
ax.set_xticks([])
ax.set_yticks([])
ax.legend(loc="upper right", fontsize=10)

plt.savefig("fig_001.png")
