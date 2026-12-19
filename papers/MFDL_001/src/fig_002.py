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

x_left = np.linspace(0.2, 0.995, 300)
x_right = np.linspace(1.005, 3.2, 300)
x_train = np.linspace(0.2, 3.2, 600)

train_floor = 0.00
t_norm = np.clip((1.0 - x_train) / 0.8, 0.0, 1.0)
train_error = train_floor + 1.55 * (t_norm ** 2.2)

peak_h = 2.65
base_l = 0.72
test_left = base_l + 1.05 * np.exp(-3.0 * (x_left - 0.2)) + (peak_h - base_l - 1.05 * np.exp(-3.0 * 0.795)) * ((x_left - 0.2) / 0.795) ** 2.6

base_r = 0.62
test_right = base_r + (peak_h - base_r) / (1.0 + 2.4 * ((x_right - 1.0) ** 1.35))

c_train = "#0072B2"
c_test = "#000000"
c_thresh = "#D55E00"
c_regime_l = "#56B4E9"
c_regime_r = "#E69F00"

fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=300)
plt.subplots_adjust(left=0.11, right=0.97, bottom=0.13, top=0.95)

ax.axvspan(0.2, 1.0, color=c_regime_l, alpha=0.07)
ax.axvspan(1.0, 3.2, color=c_regime_r, alpha=0.07)

ax.plot(x_train, train_error, color=c_train, linewidth=1.8, linestyle="--", label="Train error")

ax.plot(x_left, test_left, color=c_test, linewidth=2.0, label="Test error")
ax.plot(x_right, test_right, color=c_test, linewidth=2.0)

ax.axvline(1.0, color=c_thresh, linewidth=1.2, linestyle=":", label="Interpolation threshold")

ax.scatter([1.0], [peak_h], color="#D62728", zorder=6, s=36)
ax.text(
  1.0,
  peak_h + 0.10,
  "Peak near threshold",
  ha="center",
  va="bottom",
  fontsize=9.5,
  color="#D62728"
)

ax.text(
  0.60,
  3.82,
  "Under-parameterized\n(Classical regime)",
  ha="center",
  va="top",
  fontsize=9.5,
  color=c_train
)
ax.text(
  1.62,
  3.82,
  "Over-parameterized\n(Modern regime)",
  ha="center",
  va="top",
  fontsize=9.5,
  color=c_thresh
)

ax.set_xlabel("Model complexity", fontsize=11)
ax.set_ylabel("Expected error", fontsize=11)
ax.set_xlim(0.2, 3.2)
ax.set_ylim(0.0, 4.1)
ax.set_xticks([1.0])
ax.set_xticklabels(["Threshold"], fontsize=10, color=c_thresh)
ax.set_yticks([])
ax.legend(loc="upper right", fontsize=9.5)

plt.savefig("fig_002.png")
