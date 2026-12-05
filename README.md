# DrawGuess

DrawGuess reconnaît des croquis parmi cinq classes : avion, pomme, chat, étoile et arbre. Tu dessines à la souris ou au doigt, puis un petit CNN PyTorch propose les trois classes les plus probables. Tout tourne en local sur CPU.

## Essayer la démo web

Depuis la racine du dépôt, avec Python 3.10 à 3.12 :

```bash
python -m venv .venv
```

Active l’environnement : `.venv\Scripts\Activate.ps1` dans PowerShell ou `source .venv/bin/activate` sous macOS/Linux. Puis :

```bash
python -m pip install -r requirements.txt
python -m src.web_app
```

Ouvre [http://127.0.0.1:8000](http://127.0.0.1:8000). Les poids sont inclus dans `models/` : inutile de télécharger le jeu de données ou de réentraîner. Si le port est occupé, lance `python -m src.web_app --port 8001`.

La version bureau est toujours accessible avec `python -m src.draw_app` si Tkinter est installé.

## Modèle et résultats

- Données : [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset), 500 dessins par classe. Répartition : 1 750 dessins d’entraînement, 375 de validation et 375 de test.
- Modèle : deux blocs convolution/ReLU/max pooling, puis deux couches fully connected. Entrée : image en niveaux de gris de 28 × 28 pixels.
- Résultat historique : **88,8 % d’accuracy en validation** à l’époque 18, d’après le [journal d’entraînement](outputs/runs/20261023_212138/history.csv). Ce n’est ni le score du jeu de test ni une mesure sur les dessins réalisés dans la démo.
- Jeu de test Quick, Draw! : **86,9 % d’accuracy (326/375)**, sans réentraînement, avec le checkpoint inclus. Le chat est la classe la moins bien reconnue (F1 : 0,79).
- Limite : la démo propose toujours l’une des cinq classes, même pour un objet inconnu. Les pourcentages sont des scores softmax, pas des probabilités calibrées.

## Reproduire l’entraînement

Les fichiers bruts Quick, Draw! sont téléchargés pour chaque classe avant échantillonnage. L’entraînement réécrit le checkpoint courant dans `models/`.

```bash
python -m pip install -r requirements-train.txt
python -m src.prepare_data
python -m src.train
python -m src.evaluate
```

Pour tester le prétraitement, l’inférence et le point d’entrée HTTP :

```bash
python -m unittest discover -s tests -v
```
