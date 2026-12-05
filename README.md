# DrawGuess

**[Essayer DrawGuess dans le navigateur](https://raw.githack.com/VictorMineto/Drawguess/main/demo/index.html)**

Dessine un avion, une pomme, un chat, une étoile ou un arbre, puis clique sur **Deviner**. Le modèle classe les trois propositions les plus probables. Les poids sont chargés à la première prédiction et ton dessin reste sur ton appareil.

[![Une étoile dessinée puis reconnue par DrawGuess](demo/preview.gif)](https://raw.githack.com/VictorMineto/Drawguess/main/demo/index.html)

## Le modèle

TinyCNN est entraîné sous PyTorch sur 2 500 dessins de Google Quick, Draw!, avec 500 exemples par classe. Son meilleur score de validation est de **88,8 %** à l’époque 18 sur 375 dessins. [Historique d’entraînement](outputs/runs/20261023_212138/history.csv)

## Lancer la démo en local

Depuis la racine du dépôt, lance `python -m http.server 8000 --bind 127.0.0.1`, puis ouvre [la démo locale](http://127.0.0.1:8000/demo/). Le navigateur exécute le CNN avec les poids inclus dans `demo/weights.bin`. Après un nouvel entraînement, régénère-les avec `python -m demo.export_weights` dans ton environnement PyTorch.

## Objectif du projet

Projet personnel de CNN pour classification automatique d'un dessin fait à la main. Le but de ce projet est d'améliorer ma capacité à m'auto organiser dans un projet, à trouver de nouvelles idées pour améliorer le système petit à petit, et bien sûr améliorer ma compréhension des CNN et de Pytorch.
