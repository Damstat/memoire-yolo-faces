"""Convertit WIDER FACE au format YOLO et sépare apprentissage, validation et test."""
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

import yaml
from PIL import Image

RAW = Path("data/raw")
SORTIE = Path("data/yolo")
PART_VALIDATION = 0.10
GRAINE = 0
TAILLE = 640  # taille d'entrée des modèles


def lire_annotations(fichier):
    """Renvoie {nom de l'image: liste des boîtes}, une boîte = 10 entiers."""
    lignes = fichier.read_text(encoding="utf-8").splitlines()
    annotations, i = {}, 0
    while i < len(lignes) and lignes[i].strip():
        nom, n = lignes[i].strip(), int(lignes[i + 1])
        nb_lignes = max(n, 1)
        bloc = lignes[i + 2 : i + 2 + nb_lignes]
        annotations[nom] = [list(map(int, l.split())) for l in bloc][:n]
        i += 2 + nb_lignes
    return annotations


def convertir(partie):
    """Écrit un fichier .txt par image. Renvoie {image: hauteurs des visages à 640}."""
    dossier = RAW / f"WIDER_{partie}"
    annotations = lire_annotations(
        RAW / "wider_face_split" / f"wider_face_{partie}_bbx_gt.txt"
    )
    gardees, boites_retirees = {}, 0
    for nom, boites in annotations.items():
        with Image.open(dossier / "images" / nom) as img:
            W, H = img.size
        lignes, hauteurs = [], []
        for x, y, w, h, *attributs in boites:
            invalide = attributs[3] == 1
            # On coupe la boîte aux bords de l'image
            x1, y1 = max(x, 0), max(y, 0)
            x2, y2 = min(x + w, W), min(y + h, H)
            if invalide or x2 <= x1 or y2 <= y1:
                boites_retirees += 1
                continue
            xc, yc = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            lignes.append(f"0 {xc:.6f} {yc:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            hauteurs.append((y2 - y1) * TAILLE / max(W, H))
        if not lignes:
            continue  # image sans visage exploitable : retirée
        label = (dossier / "labels" / nom).with_suffix(".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(lignes) + "\n", encoding="utf-8")
        gardees[nom] = hauteurs
    print(f"{partie} : {len(annotations) - len(gardees)} image(s) et "
          f"{boites_retirees} boîte(s) retirées")
    return gardees


def ecrire_liste(nom_jeu, partie, images, hauteurs):
    lignes = [f"./WIDER_{partie}/images/{nom}" for nom in sorted(images)]
    (RAW / f"{nom_jeu}.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    h = [v for nom in images for v in hauteurs[nom]]
    print(f"{nom_jeu:<6}: {len(images):>6} images, {len(h):>7} visages, "
          f"hauteur médiane à {TAILLE} : {median(h):.1f} pixels, "
          f"moins de 8 pixels : {sum(v < 8 for v in h) / len(h):.1%}")


officiel_train = convertir("train")
officiel_val = convertir("val")

# 10 % de chaque catégorie d'événement pour la validation
par_evenement = defaultdict(list)
for nom in sorted(officiel_train):
    par_evenement[nom.split("/")[0]].append(nom)
alea = random.Random(GRAINE)
validation = []
for evenement in sorted(par_evenement):
    images = par_evenement[evenement]
    validation += alea.sample(images, round(len(images) * PART_VALIDATION))
apprentissage = sorted(set(officiel_train) - set(validation))

print()
ecrire_liste("train", "train", apprentissage, officiel_train)
ecrire_liste("val", "train", validation, officiel_train)
ecrire_liste("test", "val", list(officiel_val), officiel_val)

SORTIE.mkdir(parents=True, exist_ok=True)
config = {
    "path": RAW.resolve().as_posix(),
    "train": "train.txt",
    "val": "val.txt",
    "test": "test.txt",
    "names": {0: "visage"},
}
with open(SORTIE / "widerface.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
print(f"\nConfiguration écrite dans {SORTIE / 'widerface.yaml'}")