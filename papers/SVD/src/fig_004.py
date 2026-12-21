import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

IMAGE_PATH = "cover.jpg"

plt.rcParams.update({
  "font.family": "DejaVu Sans",
  "mathtext.fontset": "stix",
  "font.size": 10,
  "figure.facecolor": "white",
  "axes.facecolor": "white",
  "savefig.facecolor": "white"
})

dark = "#344054"

A = np.asarray(Image.open(IMAGE_PATH).convert("L"), dtype=float) / 255.0
m, n = A.shape

U, sigma, Vt = np.linalg.svd(A, full_matrices=False)
r = np.count_nonzero(sigma > sigma[0] * max(m, n) * np.finfo(sigma.dtype).eps)

ranks = [5, 20, 50]
norm = np.linalg.norm(A, ord="fro")

fig, axs = plt.subplots(1, 4, figsize=(12, 4.0))

axs[0].imshow(A, cmap="gray", vmin=0, vmax=1)
axs[0].text(
  0.5, -0.06,
  fr"$\mathbf{{(a)}}$ Original ($r={r}$)" + "\n"
  "Relative error: 0.00%\n"
  "Scalar count ratio: 100.00%",
  transform=axs[0].transAxes, ha="center", va="top",
  color=dark, fontsize=10, linespacing=1.6
)

for i, k in enumerate(ranks, start=1):
  Ak = (U[:, :k] * sigma[:k]) @ Vt[:k, :]
  error = np.linalg.norm(A - Ak, ord="fro") / norm
  storage = k * (m + n + 1) / (m * n)

  axs[i].imshow(Ak, cmap="gray", vmin=0, vmax=1)
  axs[i].text(
    0.5, -0.06,
    fr"$\mathbf{{({chr(97+i)})}}$ TSVD ($k={k}$)" + "\n"
    f"Relative error: {error:.2%}\n"
    f"Scalar count ratio: {storage:.2%}",
    transform=axs[i].transAxes, ha="center", va="top",
    color=dark, fontsize=10, linespacing=1.6
  )

for ax in axs:
  ax.set_axis_off()

fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.23, wspace=0.08)

fig.savefig("fig_004.png", dpi=600, bbox_inches="tight", pad_inches=0.10)
plt.close(fig)
