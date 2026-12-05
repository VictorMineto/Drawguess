import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np


def prepare_data(samples_per_class: int = 500, seed: int = 42) -> Path:
    """Prépare les 345 catégories Quick, Draw! et renvoie le dossier des données."""

    # On part de l'emplacement de ce script. La fonction utilise donc les mêmes
    # chemins depuis le terminal et depuis un notebook.
    root = Path(__file__).resolve().parents[1]
    categories_file = root / "config" / "quickdraw_345.txt"
    raw_dir = root / "data" / "raw"

    # Chaque expérience a son dossier : un essai à 2 000 dessins par classe
    # ne remplacera pas les fichiers du premier essai à 500 dessins.
    output_dir = (
        root / "data" / "processed" / "quickdraw345"
        / f"n{samples_per_class}_seed{seed}"
    )
    cache_dir = output_dir / "cache"

    # L'ordre des lignes définit les identifiants : classes[0] correspond au
    # label 0, classes[1] au label 1, etc. On garde cet ordre partout.
    classes = [
        line.strip()
        for line in categories_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(classes) != 345 or len(set(classes)) != 345:
        raise ValueError("Le fichier doit contenir 345 catégories distinctes.")

    n_val = 75
    n_test = 75
    n_train = samples_per_class - n_val - n_test
    if n_train < 1:
        raise ValueError("Il faut au moins 151 dessins par catégorie.")
    if seed < 0:
        raise ValueError("La graine aléatoire doit être positive ou nulle.")

    cache_dir.mkdir(parents=True, exist_ok=True)

    # On remplit les tableaux directement, classe par classe. Les pixels restent
    # en uint8 (0 à 255). La conversion en float32 se fera à l'entraînement.
    counts = {"train": n_train, "val": n_val, "test": n_test}
    images = {
        split: np.empty((len(classes) * count, 28, 28), dtype=np.uint8)
        for split, count in counts.items()
    }
    # Les dessins de chaque classe occupent un bloc contigu dans chaque fichier.
    # Le DataLoader mélangera le jeu d'entraînement avec shuffle=True.
    labels = {
        split: np.repeat(np.arange(len(classes), dtype=np.int64), count)
        for split, count in counts.items()
    }

    base_url = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"

    for label, class_name in enumerate(classes):
        # Inclure le label ET le nom évite de réutiliser le mauvais cache si
        # quelqu'un change un jour l'ordre des catégories dans le fichier texte.
        cache_file = cache_dir / f"{label:03d}_{class_name}.npy"

        if cache_file.exists():
            selected = np.load(cache_file, allow_pickle=False)
        else:
            # Si l'ancien projet contient déjà cette catégorie dans data/raw,
            # on la réutilise. Sinon, le téléchargement est temporaire.
            with TemporaryDirectory(dir=cache_dir) as temp:
                temp_dir = Path(temp)
                source = raw_dir / f"{class_name}.npy"

                if not source.exists():
                    source = temp_dir / "raw.npy"
                    url = f"{base_url}/{quote(class_name, safe='')}.npy"
                    print(f"[{label + 1}/345] Téléchargement de {class_name}")
                    urlretrieve(url, source)

                # mmap_mode permet de lire uniquement les lignes sélectionnées
                # en mémoire, même si le fichier brut contient 100 000 dessins.
                raw = np.load(source, mmap_mode="r", allow_pickle=False)
                if raw.shape[1:] not in ((784,), (28, 28)):
                    raise ValueError(f"Format inattendu pour {class_name} : {raw.shape}")
                if len(raw) < samples_per_class:
                    raise ValueError(f"Pas assez de dessins pour {class_name}.")

                # Chaque classe a son propre tirage reproductible. On permute
                # tous les indices AVANT de prendre les N premiers. Ainsi, avec
                # la même graine et le même fichier source, passer de 500 à
                # 2 000 conserve exactement les 500 premiers dessins sélectionnés.
                rng = np.random.default_rng([seed, label])
                indices = rng.permutation(len(raw))[:samples_per_class]
                selected = np.asarray(raw[indices], dtype=np.uint8).reshape(-1, 28, 28)
                del raw  # Libère le fichier avant son nettoyage, notamment sous Windows.

                # Le cache définitif n'apparaît qu'après une écriture complète.
                # Après une interruption, seules les catégories manquantes
                # devront être téléchargées et échantillonnées.
                temp_cache = temp_dir / "selected.npy"
                np.save(temp_cache, selected)
                temp_cache.replace(cache_file)

        if selected.shape != (samples_per_class, 28, 28) or selected.dtype != np.uint8:
            raise ValueError(f"Cache invalide pour {class_name} : {cache_file}")

        # Les 75 premiers dessins sont réservés à la validation, les 75 suivants
        # au test. Tous les autres servent à l'entraînement. Augmenter N ajoute
        # donc uniquement des dessins d'entraînement.
        parts = {
            "val": selected[:n_val],
            "test": selected[n_val:n_val + n_test],
            "train": selected[n_val + n_test:],
        }
        for split, part in parts.items():
            start = label * counts[split]
            images[split][start:start + len(part)] = part

    # L'ancien code d'entraînement attend deux clés : "images" et "labels".
    # On garde ce format et on vérifie l'équilibre exact de chaque jeu.
    for split, count in counts.items():
        class_counts = np.bincount(labels[split], minlength=len(classes))
        if not np.all(class_counts == count):
            raise ValueError(f"Répartition incorrecte dans le jeu {split}.")

        np.savez_compressed(
            output_dir / f"{split}.npz",
            images=images[split],
            labels=labels[split],
        )
        print(f"{split} : {len(labels[split]):,} dessins ({count} par classe)")

    (output_dir / "classes.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Une grille de 16 classes réparties dans la liste suffit pour vérifier
    # visuellement l'orientation des dessins et leur association aux labels.
    fig, axes = plt.subplots(4, 4, figsize=(9, 9))
    preview_labels = np.linspace(0, len(classes) - 1, 16, dtype=int)
    for ax, label in zip(axes.flat, preview_labels):
        ax.imshow(images["train"][label * n_train], cmap="gray", vmin=0, vmax=255)
        ax.set_title(classes[label])
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "sample_grid.png")
    plt.close(fig)

    return output_dir

if __name__ == "__main__":
    print(f"Données disponibles dans {prepare_data()}")