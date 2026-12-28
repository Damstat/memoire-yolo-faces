"""Dessine les boîtes converties sur quelques images, pour un contrôle visuel."""
import random
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

RAW = Path("data/raw")
SORTIE = Path("results/figures")

images = (RAW / "train.txt").read_text(encoding="utf-8").split("\n")[:-1]
choix = random.Random(1).sample(images, 6)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, ligne in zip(axes.flat, choix):
    chemin = RAW / ligne
    label = Path(str(chemin).replace("images", "labels")).with_suffix(".txt")
    img = Image.open(chemin)
    W, H = img.size
    ax.imshow(img)
    for boite in label.read_text(encoding="utf-8").splitlines():
        _, xc, yc, w, h = map(float, boite.split())
        ax.add_patch(plt.Rectangle(((xc - w / 2) * W, (yc - h / 2) * H), w * W, h * H,
                                   fill=False, edgecolor="lime", linewidth=1.5))
    ax.set_title(chemin.parent.name)
    ax.axis("off")
SORTIE.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(SORTIE / "controle_annotations.png", dpi=110)
print("Figure enregistrée dans", SORTIE / "controle_annotations.png")