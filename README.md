# ShapeVision

Système de **recherche d'images par le contenu (CBIR)** fondé **exclusivement** sur des descripteurs de **forme, de contour et de squelette**, appliqué au jeu de silhouettes `Formes` (180 images, 10 classes).

Le projet contient : un moteur Python modulaire (`src/shapevision`), des commandes terminal, une plateforme Web Flask, 6 notebooks exécutés, 101 tests, les résultats expérimentaux (CSV + figures) et un rapport PDF (`report/ShapeVision_rapport.pdf`).

## Résultats principaux (leave-one-out, 179 requêtes)

Tous les chiffres sont produits par `scripts/evaluate.py` (fichiers dans `results/`). Plancher d'un classement aléatoire : MAP = 0.129.

| Vecteur | Distance | P@5 | P@10 | P@20 | R@10 | MAP |
|---|---|---|---|---|---|---|
| Forme | euclidean | 0.902 | 0.847 | 0.730 | 0.448 | 0.814 |
| Forme | manhattan | 0.907 | 0.853 | 0.728 | 0.451 | 0.812 |
| Forme | cosine | 0.903 | 0.829 | 0.718 | 0.439 | 0.800 |
| Squelette | euclidean | 0.770 | 0.687 | 0.556 | 0.363 | 0.620 |
| Squelette | manhattan | 0.756 | 0.656 | 0.536 | 0.347 | 0.603 |
| Squelette | cosine | 0.768 | 0.701 | 0.573 | 0.371 | 0.646 |
| Combiné | euclidean | 0.916 | 0.849 | 0.694 | 0.449 | 0.794 |
| Combiné | manhattan | 0.923 | 0.863 | 0.720 | 0.456 | 0.812 |
| Combiné | cosine | 0.928 | 0.850 | 0.698 | 0.450 | 0.795 |

* La **forme** est le vecteur le plus performant (MAP 0.814 en euclidienne) ; le **squelette seul** est nettement plus faible mais très au-dessus du hasard.
* La **concaténation** n'améliore pas nettement le MAP, mais donne un P@5 légèrement supérieur à la forme seule pour les trois distances. Les écarts de quelques millièmes ne sont pas interprétables (pas de test de significativité).
* Precision@20 est plafonnée (~0,95) car chaque classe compte au plus 20 images.
* Les choix de prétraitement ont été fixés **avant** les comparaisons ; le tableau de sensibilité (`results/preprocessing_comparison.csv`) n'a pas servi à optimiser les paramètres (voir `docs/guide_soutenance.md`).

## Structure

```
ShapeVision/
├── src/shapevision/     moteur : preprocessing, descriptors_shape, descriptors_skeleton, features,
│                        index, distances, search, metrics, evaluation, duplicates, visualization, config
├── scripts/             build_index.py · search.py · evaluate.py · compare_preprocessing.py
│                        inspect_dataset.py · make_*.py · run_all.py
├── webapp/              app.py (Flask) · templates/ · static/ (CSS, JS)
├── notebooks/           01 dataset · 02 prétraitement · 03 forme · 04 squelette · 05 recherche · 06 expériences
├── tests/               101 tests (unitaires + intégration + Web)
├── data/raw/Formes/     images originales (non modifiées)
├── index/               features.npz · metadata.json · features.csv
├── results/             CSV d'évaluation + figures
├── docs/                diagnostic phase 1 · guide de soutenance · captures de l'interface
└── report/              ShapeVision_rapport.pdf
```

## Installation

Python ≥ 3.10.

**Linux / macOS**
```bash
cd ShapeVision
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

**Windows (PowerShell)**
```powershell
cd ShapeVision
py -m venv .venv
.venv\Scripts\Activate.ps1      # si bloqué : Set-ExecutionPolicy -Scope Process RemoteSigned
pip install -r requirements-dev.txt
```
(`requirements.txt` suffit pour le moteur et le Web ; `requirements-lock.txt` donne les versions exactes utilisées.)

## Utilisation en terminal

L'index est fourni dans `index/`. Pour le reconstruire :
```bash
python scripts/build_index.py                         # (Windows : py scripts\build_index.py)
```
Recherche d'images similaires (nom d'une image de la base **ou** chemin d'un fichier) :
```bash
python scripts/search.py bat-10.jpg --kind combined --metric manhattan --top 5
```
`--kind` : `shape` | `skeleton` | `combined` · `--metric` : `euclidean` | `manhattan` | `cosine` · `--top` : 5, 10, 20…

Sortie réelle de la commande ci-dessus :
```
Requête : bat-10.jpg | vecteur : combined | distance : manhattan | Top-5
Rang  Image             Classe      Distance
   1  bat-11.jpg        bat          11.7334
   2  bat-7.jpg         bat          21.8586
   3  bat-2.jpg         bat          22.6235
   4  bat-3.jpg         bat          24.6016
   5  carriage-12.jpg   carriage     26.0699
```
La requête est exclue de ses résultats lorsqu'elle appartient à la base.

Évaluation (leave-one-out, Precision@K, Recall@K, MAP, ablations, baseline aléatoire, évaluation dédupliquée) :
```bash
python scripts/evaluate.py
python scripts/compare_preprocessing.py               # sensibilité aux prétraitements (~2 min)
```
Tout reconstruire (diagnostic, figures, index, évaluation, notebooks, rapport) :
```bash
python scripts/run_all.py
```

## Plateforme Web

```bash
python webapp/app.py            # http://127.0.0.1:5000
```
Pages : **Dashboard**, **Image Search** (upload ou image de la base, choix du vecteur, de la distance et de K ; requête, contours, squelettes, distances), **Dataset Explorer**, **Descriptor Analysis**, **Evaluation**.
Le backend appelle le vrai moteur ; aucune donnée statique. Sécurité de base : extensions autorisées, 5 Mo max, décodage réel de l'image, rejet des fichiers sans silhouette, K borné, CSP stricte, aucun upload conservé. Si `results/` est vide, la page Evaluation affiche une erreur explicite. Ne pas exposer `app.py` tel quel sur Internet (serveur de développement Flask).

## Notebooks

```bash
jupyter lab notebooks/            # ou : python scripts/make_notebooks.py --execute
```
Les notebooks livrés sont déjà exécutés ; leurs observations finales sont calculées par le code.

## Tests

```bash
python -m pytest -q
```

## Choix méthodologiques en bref

| Sujet | Choix | Raison |
|---|---|---|
| Polarité | moyenne des 4 coins | la règle « classe minoritaire » échoue sur 40/180 images |
| Binarisation | seuil 127 | images bimodales (Otsu = 127 sur toutes) |
| Bruit | composantes < 1 % retirées ; trous < 0,05 % comblés | bruit ≤ 20 px ; l'œil des oiseaux est conservé |
| Normalisation | recadrage + 256 px | l'objet occupe de 7 % à 71 % de l'image |
| Forme (13) | circularité, aspect, solidité, convexité, rectangularité, excentricité, Hu ×7 | rapports sans dimension, invariants échelle/translation/rotation |
| Squelette (8) | longueur, extrémités, branchements, composantes, longueurs de branches, rayon | description topologique et métrique |
| Élagage | adaptatif (dépassement < 4 % du disque inscrit) | un seuil de longueur fixe n'élimine pas les épines de Zhang |
| Scaler | z-score ajusté sur l'index ; ré-ajusté sans la requête en évaluation | pas de fuite de données |
| `car-01` | dans la base, exclue des requêtes | classe à 1 image : pas de pertinent |

## Limites connues

* Étiquettes déduites des noms de fichiers ; une classe à une seule image.
* Pas de test statistique ni de jeu de validation indépendant.
* Descripteurs corrélés dans le vecteur Forme : une variante sans redondance obtient un MAP de 0.836 (contre 0.814) ; elle est présentée comme ablation, non adoptée (choix examiné après coup).
* `n_components` vaut toujours 1 sur ce jeu (aucun apport).
* 38 images possèdent une copie miroir/rotation ; effet mesuré faible (voir le rapport, section 8.4).

## Notes de version (corrections)

* **Application Web** : correction d'un double arrondi dans `/api/evaluation` (4 décimales côté serveur puis 3 côté navigateur) qui affichait le plancher aléatoire à `0.130` au lieu de `0.129` ; test de non-régression ajouté.
* **Figures** : légendes déplacées hors des graphiques et libellés en français (`map_comparison.png`, `ap_per_class.png`, `preprocessing_comparison.png`). Les résultats numériques sont inchangés.
* **Captures** (`docs/screenshots/`) : refaites sur la version actuelle de l'interface ; `search_camel5.png` montre `camel-5.jpg` choisie dans la base (requête exclue, comme en évaluation).

## Contexte, jeu de données et licence

Projet réalisé dans le cadre du Master 2 Intelligence Artificielle et Data Science (FST de Tanger, Université Abdelmalek Essaâdi), encadré par M'hamed AIT KBIR.

* **Code** : licence MIT (voir `LICENSE`).
* **Jeu de données** : les 180 silhouettes de `data/raw/Formes/` ont été fournies avec le sujet du devoir ; elles ne sont pas la propriété de l'auteur du code et ne sont couvertes **ni** par la licence MIT ci-dessus **ni** garanties redistribuables. Leurs droits restent ceux de leurs auteurs.
