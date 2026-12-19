import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
  "font.family": "DejaVu Sans",
  "mathtext.fontset": "stix",
  "font.size": 10,
  "axes.titlesize": 12,
  "figure.facecolor": "white",
  "axes.facecolor": "white",
  "savefig.facecolor": "white"
})

blue, teal, red = "#35618D", "#328276", "#C06446"
gray, dark = "#A0AAB4", "#344054"
colors = [blue, teal, red]

sigma = np.array([1.65, 1.10, 0.60])
V = np.eye(3)

alpha, beta = np.deg2rad([25, -15])

Rz = np.array([
  [np.cos(alpha), -np.sin(alpha), 0],
  [np.sin(alpha), np.cos(alpha), 0],
  [0, 0, 1]
])

Ry = np.array([
  [np.cos(beta), 0, np.sin(beta)],
  [0, 1, 0],
  [-np.sin(beta), 0, np.cos(beta)]
])

U = Rz @ Ry
Sigma = np.diag(sigma)
A = U @ Sigma @ V.T

theta = np.linspace(0, 2 * np.pi, 121)
phi = np.linspace(0, np.pi, 61)
Theta, Phi = np.meshgrid(theta, phi)

X = np.sin(Phi) * np.cos(Theta)
Y = np.sin(Phi) * np.sin(Theta)
Z = np.cos(Phi)

S = np.stack((X, Y, Z))
E = (A @ S.reshape(3, -1)).reshape(S.shape)

def configure(ax):
  ax.set(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), zlim=(-1.9, 1.9))
  ax.set_box_aspect((1, 1, 1), zoom=1.85)
  ax.set_proj_type("ortho")
  ax.view_init(elev=25, azim=-28)
  ax.set_axis_off()

def surface(ax, points, color, edgecolor):
  ax.plot_surface(
    *points, color=color, alpha=0.38,
    rcount=61, ccount=121, edgecolor="none",
    shade=True, antialiased=True, zorder=1
  )
  ax.plot_wireframe(
    *points, rstride=6, cstride=10,
    color=edgecolor, linewidth=0.45, alpha=0.48, zorder=2
  )
  ax.scatter(
    0, 0, 0, c=dark, s=14,
    depthshade=False, edgecolors="white",
    linewidths=0.5, zorder=5
  )

def vector(ax, v, color, label, scale=1.16):
  ax.plot(
    [-v[0], v[0]], [-v[1], v[1]], [-v[2], v[2]],
    color=color, ls="--", lw=0.9, alpha=0.55, zorder=3
  )
  ax.quiver(
    0, 0, 0, *v, color=color, linewidth=2.2,
    arrow_length_ratio=0.12, zorder=6
  )
  ax.text(
    *(scale * v), label, color=color,
    fontsize=12, ha="center", va="center", zorder=7,
    bbox=dict(
      boxstyle="round,pad=0.2", fc="#E8EBEE",
      ec="none", alpha=0.85
    )
  )

fig = plt.figure(figsize=(11.0, 4.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.50, 1], wspace=0)

ax1 = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2], projection="3d", computed_zorder=False)

configure(ax1)
configure(ax3)

surface(ax1, S, "#A9C4DE", "#718DA8")
surface(ax3, E, "#A9D0C2", "#709B91")

for i, color in enumerate(colors):
  v = V[:, i]
  u = U[:, i]

  vector(ax1, v, color, fr"$\boldsymbol{{v}}_{i+1}$")
  vector(ax3, sigma[i] * u, color, fr"$\sigma_{i+1}\boldsymbol{{u}}_{i+1}$", scale=1.20)

ax1.set_title("Unit sphere", color=dark, y=1, pad=0)
ax3.set_title("Ellipsoid", color=dark, y=1, pad=0)

ax1.text2D(
  0.5, 0.06, r"$\|\boldsymbol{v}_i\|_2=1$",
  transform=ax1.transAxes, ha="center",
  color=dark, fontsize=11
)

ax3.text2D(
  0.5, 0.06, r"$\|\sigma_i\boldsymbol{u}_i\|_2=\sigma_i$",
  transform=ax3.transAxes, ha="center",
  color=dark, fontsize=11
)

for i, color in enumerate(colors):
  ax3.text2D(
    0.17 + 0.33 * i, 0.14,
    fr"$\sigma_{i+1}={sigma[i]:.2f}$",
    transform=ax3.transAxes, ha="center",
    color=color, fontsize=10
  )

ax2.set(xlim=(0, 1), ylim=(0, 1))
ax2.set_axis_off()

ax2.annotate(
  "", xy=(0.96, 0.62), xytext=(0.04, 0.62),
  arrowprops=dict(
    arrowstyle="-|>", color=blue,
    linewidth=1.6, mutation_scale=14
  )
)

ax2.text(
  0.5, 0.71, r"$\mathscr{A}$",
  ha="center", va="center", color=blue, fontsize=15
)

ax2.text(
  0.5, 0.56,
  r"$\boldsymbol{A}\boldsymbol{v}_i=\sigma_i\boldsymbol{u}_i$",
  ha="center", va="center", color=dark, fontsize=13
)

ax2.annotate(
  "", xy=(0.04, 0.38), xytext=(0.96, 0.38),
  arrowprops=dict(
    arrowstyle="-|>", color=red,
    linewidth=1.6, mutation_scale=14
  )
)

ax2.text(
  0.5, 0.29, r"$\mathscr{A}^{\mathrm{T}}$",
  ha="center", va="center", color=red, fontsize=15
)

ax2.text(
  0.5, 0.44,
  r"$\boldsymbol{A}^{\mathrm{T}}\boldsymbol{u}_i=\sigma_i\boldsymbol{v}_i$",
  ha="center", va="center", color=dark, fontsize=13
)

fig.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.94)

fig.savefig("fig_001.png", dpi=600, bbox_inches="tight", pad_inches=0.10)
plt.close(fig)
