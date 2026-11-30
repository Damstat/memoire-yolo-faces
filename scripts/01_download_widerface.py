"""Télécharge et décompresse WIDER FACE dans data/raw/."""
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

FILES = ["WIDER_train.zip", "WIDER_val.zip", "wider_face_split.zip"]

for name in FILES:
    print(f"Téléchargement de {name}...")
    path = hf_hub_download(
        repo_id="CUHK-CSE/wider_face",
        filename=f"data/{name}",
        repo_type="dataset",
        local_dir=RAW,
    )
    print(f"Décompression de {name}...")
    with zipfile.ZipFile(path) as z:
        z.extractall(RAW)

print("Terminé.")