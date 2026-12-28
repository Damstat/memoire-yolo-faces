"""Vérifie que WIDER FACE est complet et affiche ses statistiques."""
from pathlib import Path
from statistics import median

RAW = Path("data/raw")


def lire_annotations(fichier):
    """Renvoie {nom de l'image: liste des boîtes}, une boîte = 10 entiers."""
    lignes = fichier.read_text(encoding="utf-8").splitlines()
    annotations, i = {}, 0
    while i < len(lignes) and lignes[i].strip():
        nom, n = lignes[i].strip(), int(lignes[i + 1])
        nb_lignes = max(n, 1)  # une image sans visage garde une ligne de zéros
        bloc = lignes[i + 2 : i + 2 + nb_lignes]
        annotations[nom] = [list(map(int, l.split())) for l in bloc][:n]
        i += 2 + nb_lignes
    return annotations


for partie in ["train", "val"]:
    annotations = lire_annotations(
        RAW / "wider_face_split" / f"wider_face_{partie}_bbx_gt.txt"
    )
    dossier = RAW / f"WIDER_{partie}" / "images"
    manquantes = [nom for nom in annotations if not (dossier / nom).exists()]
    boites = [b for liste in annotations.values() for b in liste]
    # x, y, largeur, hauteur, flou, expression, éclairage, invalide, occultation, pose
    hauteurs = [b[3] for b in boites if b[2] > 0 and b[3] > 0]
    total = len(boites)

    print(f"\n=== {partie} ===")
    print(f"Images                : {len(annotations)} ({len(manquantes)} manquante(s))")
    print(f"Images sans visage    : {sum(not l for l in annotations.values())}")
    print(f"Visages               : {total}")
    print(f"Visages invalides     : {sum(b[7] == 1 for b in boites)}")
    print(f"Boîtes de taille nulle: {total - len(hauteurs)}")
    print(f"Visages par image     : médiane {median(len(l) for l in annotations.values())}, "
          f"max {max(len(l) for l in annotations.values())}")
    print(f"Hauteur médiane       : {median(hauteurs)} pixels")
    print(f"Hauteur <= 50 pixels  : {sum(h <= 50 for h in hauteurs) / len(hauteurs):.1%}")
    print(f"Fortement occultés    : {sum(b[8] == 2 for b in boites) / total:.1%}")
    print(f"Fortement flous       : {sum(b[4] == 2 for b in boites) / total:.1%}")