# DrawGuess

**[Essayer DrawGuess dans le navigateur](https://raw.githack.com/VictorMineto/Drawguess/main/demo/index.html)**

Dessine un avion, une pomme, un chat, une étoile ou un arbre, puis clique sur **Deviner**. Le modèle classe les trois propositions les plus probables. Les poids sont chargés à la première prédiction et ton dessin reste sur ton appareil.

[![Une étoile dessinée puis reconnue par DrawGuess](demo/preview.gif)](https://raw.githack.com/VictorMineto/Drawguess/main/demo/index.html)

## Le modèle

TinyCNN est entraîné sous PyTorch sur 2 500 dessins de Google Quick, Draw!, avec 500 exemples par classe. Son meilleur score de validation est de **88,8 %** à l’époque 18 sur 375 dessins. [Historique d’entraînement](outputs/runs/20261023_212138/history.csv)

