"""Génère (et exécute avec --execute) les 6 notebooks. Usage : python scripts/make_notebooks.py --execute"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

NB = Path(__file__).resolve().parents[1] / "notebooks"
SETUP = '''import sys, pathlib, warnings
warnings.filterwarnings("ignore")
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": .3})
from shapevision.config import DATA_DIR, INDEX_DIR, RESULTS_DIR, EngineParams
'''
md = lambda s: nbf.v4.new_markdown_cell(s.strip())
code = lambda s: nbf.v4.new_code_cell(s.strip())


def save(name, cells, execute):
    nb = nbf.v4.new_notebook(cells=[code(SETUP)] + cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    path = NB / f"{name}.ipynb"
    if execute:
        NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
    nbf.write(nb, path)
    print("écrit", path.name)


# ------------------------------------------------------------------ 01
NB1 = [
md("""# 01 · Analyse du dataset `Formes`
**Objectif.** Inspecter réellement les 180 images avant toute décision méthodologique : formats, dimensions, polarité, bruit, composantes multiples, trous, classes. Tous les chiffres sont calculés par `scripts/inspect_dataset.py` (relu ici depuis `results/dataset_diagnostic.csv`) et les observations en fin de notebook sont **générées par le code**."""),
code("""import subprocess
csv = RESULTS_DIR / "dataset_diagnostic.csv"
if not csv.exists():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "inspect_dataset.py")], check=True)
df = pd.read_csv(csv)
print(len(df), "images |", df.ext.value_counts().to_dict(), "| classes :", df["class"].nunique())
df.head()"""),
md("## Classes et déséquilibre\nLes étiquettes sont déduites du nom de fichier (`classe-numéro.jpg`) : il n'existe aucune autre vérité terrain."),
code("""cnt = df["class"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(cnt.index, cnt.values, color=["#c0392b" if v != 20 else "#2c7fb8" for v in cnt.values])
ax.set_title("Images par classe"); ax.tick_params(axis="x", rotation=40)
for i, v in enumerate(cnt.values): ax.text(i, v + .3, v, ha="center")
plt.show()
print("Classes ≠ 20 images :", cnt[cnt != 20].to_dict())"""),
md("## Dimensions\nLes images n'ont pas la même taille : l'aire en pixels n'est donc pas comparable d'une image à l'autre."),
code("""fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].scatter(df.width, df.height, c=pd.factorize(df["class"])[0], cmap="tab10", s=14)
ax[0].set_xlabel("largeur"); ax[0].set_ylabel("hauteur"); ax[0].set_title("Dimensions")
df.boxplot(column="pct_fg", by="class", ax=ax[1], rot=40); ax[1].set_title("% de pixels « objet » par classe"); plt.suptitle("")
plt.show()
print("Tailles distinctes :", df[["width", "height"]].drop_duplicates().shape[0],
      "| largeur", df.width.min(), "-", df.width.max(), "| hauteur", df.height.min(), "-", df.height.max())"""),
md("""## Polarité et binarisation
Hypothèse à tester : « l'objet est la classe minoritaire de pixels ». On la compare à la règle des **coins** (moyenne des 4 coins sombre ⇒ fond noir)."""),
code("""print("Objet blanc sur fond noir :", int(df.object_is_white.sum()), "/", len(df))
print("Images où la règle 'minoritaire' se trompe :", int(df.minority_rule_wrong.sum()), "→", df[df.minority_rule_wrong]["class"].value_counts().to_dict())
print("Écart max seuil fixe 127 vs Otsu (% de pixels) :", df.fixed127_vs_otsu_pct_diff.max())
print("Pixels hors {0,255} (artefacts JPEG), moyenne : %.3f %%" % df.pct_pixels_not_binary.mean())"""),
md("## Bruit, trous, bord\nComposantes secondaires, trous internes et objets touchant le bord de l'image."),
code("""print("Images avec >1 composante :", int((df.n_components > 1).sum()), "| aire max de la 2e composante :", int(df.second_cc_area_px.max()), "px")
print(df[df.n_components > 1][["file", "n_components", "second_cc_area_px"]].to_string(index=False))
print("\\nImages avec trous :", int((df.n_holes > 0).sum()), "→", df[df.n_holes > 0]["class"].value_counts().to_dict())
print("Plus gros trou (px) :", int(df.largest_hole_px.max()), "| Objets touchant le bord :", int(df.touches_border.sum()), df[df.touches_border]["class"].value_counts().to_dict())"""),
md("## Planche-contact des 180 images\nUne ligne = une classe, recadrée sur l'objet. Permet de juger visuellement la fiabilité des étiquettes."),
code("""from IPython.display import Image
Image(filename=str(RESULTS_DIR / "figures" / "contact_sheet_all.png"))"""),
md("""## Copies géométriques (miroir / rotation 90°)
Un contrôle d'égalité de pixels ne voit aucun doublon. On cherche donc des copies **transformées** (voir `src/shapevision/duplicates.py`)."""),
code("""from shapevision.index import ShapeIndex
from shapevision.duplicates import find_duplicates
idx = ShapeIndex.load(INDEX_DIR)
dups = find_duplicates(idx, DATA_DIR)
by_class = pd.Series([n.split("-")[0] for n in dups]).value_counts().to_dict()
print("Images ayant ≥1 copie miroir/rotation :", len(dups), "/", len(idx), "→", by_class)"""),
md("## Observations (générées à partir des mesures)"),
code("""print("1. Dataset :", len(df), "images .jpg, tous en niveaux de gris encodés RGB (écart max entre canaux =", int(df.rgb_channel_max_diff.max()), ").")
print("2. Étiquettes :", df["class"].nunique(), "classes ; déséquilibre max/min =", df["class"].value_counts().max(), "/", df["class"].value_counts().min(), "(", cnt[cnt != 20].to_dict(), "hors 20).")
print("3. Polarité : objet blanc sur fond noir partout ; la règle 'minoritaire' échouerait sur", int(df.minority_rule_wrong.sum()), "images.")
print("4. Binarisation : seuil fixe et Otsu identiques (écart max", df.fixed127_vs_otsu_pct_diff.max(), "%) → images quasi parfaitement bimodales.")
print("5. Bruit : composantes parasites de ≤", int(df.second_cc_area_px.max()), "px sur", int((df.n_components > 1).sum()), "images ; trous sur", int((df.n_holes > 0).sum()), "images.")
print("6. Échelle : l'objet occupe de", round(df.pct_fg.min(), 1), "% à", round(df.pct_fg.max(), 1), "% de l'image → normalisation indispensable.")
print("7. Le dataset contient des copies miroir/rotation (", len(dups), "images concernées) : effet mesuré dans le notebook 06.")"""),
]

# ------------------------------------------------------------------ 02
NB2 = [
md("""# 02 · Prétraitement
Pipeline (voir `src/shapevision/preprocessing.py`) : lecture → niveaux de gris → seuil (127) → polarité par les coins → suppression des composantes < 1 % de la plus grande → comblement des trous < 0,05 % de l'objet → recadrage + redimensionnement (256 px) .

Les originaux ne sont jamais modifiés (les étapes travaillent sur des copies)."""),
code("""from shapevision.preprocessing import preprocess
names = ["apple-1", "bat-18", "bird-11", "classic-12", "children-1"]
fig, axs = plt.subplots(4, len(names), figsize=(3 * len(names), 11))
for j, n in enumerate(names):
    r = preprocess(DATA_DIR / f"{n}.jpg")
    for i, (im, t) in enumerate([(r.gray, "originale (gris)"), (r.binary, "binaire brute"), (r.clean, "nettoyée"), (r.normalized, "normalisée")]):
        axs[i, j].imshow(im, cmap="gray"); axs[i, j].axis("off"); axs[i, j].set_title(f"{n}\\n{t}" if i == 0 else t, fontsize=9)
    print(n, "| inversée :", r.inverted, "| composantes retirées :", r.n_removed_components, "| trous comblés :", r.n_filled_holes, "| forme normalisée :", r.normalized.shape)
plt.tight_layout(); plt.show()"""),
md("""## Justification de chaque étape
| Étape | Justification (mesurée en notebook 01) |
|---|---|
| Niveaux de gris | canaux RGB quasi identiques |
| Seuil 127 | marge de séparation fond/objet très large ; Otsu donne le même masque |
| Polarité par les coins | la règle « classe minoritaire » échoue sur 40 images |
| Retrait de composantes < 1 % | seul du bruit (≤ 20 px) est retiré ; une vraie 2e partie serait conservée |
| Comblement des petits trous | trous ≤ 5 px = bruit ; les gros trous (œil d'oiseau) sont conservés |
| Recadrage + 256 px | l'objet occupe de 7 % à 71 % de l'image : invariance à l'échelle/translation |"""),
md("## Effet du comblement des trous (bird-11) et du bruit (bat-18)"),
code("""from shapevision.config import PreprocessParams
import dataclasses
P = PreprocessParams()
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (n, p, t) in zip(axs, [("bird-11", dataclasses.replace(P, hole_fill_ratio=None), "sans comblement"), ("bird-11", P, "avec comblement 0,05 %"),
                               ("bat-18", dataclasses.replace(P, min_component_ratio=0.0), "sans retrait du bruit"), ("bat-18", P, "avec retrait")]):
    r = preprocess(DATA_DIR / f"{n}.jpg", p); ax.imshow(r.clean, cmap="gray"); ax.set_title(f"{n} · {t}\\ncomp. retirées={r.n_removed_components}, trous comblés={r.n_filled_holes}", fontsize=9); ax.axis("off")
plt.show()"""),
md("## Polarité : règle des coins vs règle « minoritaire »\nExemple sur des images où l'objet couvre plus de 50 % des pixels."),
code("""fig, axs = plt.subplots(2, 4, figsize=(13, 6))
for j, n in enumerate(["bell-3", "apple-5", "classic-11", "classic-20"]):
    for i, pol in enumerate(["corners", "minority"]):
        r = preprocess(DATA_DIR / f"{n}.jpg", dataclasses.replace(P, polarity=pol))
        axs[i, j].imshow(r.binary, cmap="gray"); axs[i, j].axis("off"); axs[i, j].set_title(f"{n} · {pol}\\nobjet = {r.binary.mean()*100:.0f} % des pixels", fontsize=9)
plt.show()"""),
md("""## Comparaison chiffrée des paramètres
Ces résultats viennent de `scripts/compare_preprocessing.py` (MAP leave-one-out, distance euclidienne). **Précaution méthodologique :** les valeurs par défaut ont été fixées *avant* ces expériences, sur des critères géométriques. Choisir la meilleure variante *d'après* le MAP serait un réglage sur le jeu de test (biais optimiste) : le tableau sert donc à mesurer la **sensibilité**, pas à optimiser."""),
code("""pc = pd.read_csv(RESULTS_DIR / "preprocessing_comparison.csv")
pc[["variante", "MAP_shape", "MAP_skeleton", "MAP_combined", "P@10_combined"]].round(3)"""),
code("""ref = pc.iloc[0]
d = pc.set_index("variante")[["MAP_shape", "MAP_skeleton", "MAP_combined"]].sub(ref[["MAP_shape", "MAP_skeleton", "MAP_combined"]])
d.round(3).style.background_gradient(cmap="RdYlGn", vmin=-.15, vmax=.15) if hasattr(d, "style") else d.round(3)"""),
md("## Observations (générées)"),
code("""pol = pc[pc.variante.str.contains("minoritaire")].iloc[0]
print(f"• Polarité 'minoritaire' : MAP forme {ref.MAP_shape:.3f} → {pol.MAP_shape:.3f} ({pol.MAP_shape-ref.MAP_shape:+.3f}) ; combiné {ref.MAP_combined:.3f} → {pol.MAP_combined:.3f} : la polarité est le choix le plus critique.")
for key in ["Otsu", "fixe 200"]:
    v = pc[pc.variante.str.contains(key)].iloc[0]; print(f"• {v.variante} : ΔMAP forme {v.MAP_shape-ref.MAP_shape:+.4f}, squelette {v.MAP_skeleton-ref.MAP_skeleton:+.4f} (aucun effet attendu : images bimodales).")
v = pc[pc.variante.str.contains("sans élagage")].iloc[0]; print(f"• Sans élagage du squelette : MAP squelette {ref.MAP_skeleton:.3f} → {v.MAP_skeleton:.3f} ({v.MAP_skeleton-ref.MAP_skeleton:+.3f}) : l'élagage stabilise les comptages de branches.")
others = pc.iloc[[4, 5, 6, 7, 8, 10, 11]]
print("• Variantes restantes : écart max de MAP forme", round((others.MAP_shape-ref.MAP_shape).abs().max(), 3), "; de MAP squelette", round((others.MAP_skeleton-ref.MAP_skeleton).abs().max(), 3), "(squelette plus sensible au prétraitement que la forme).")"""),
]

# ------------------------------------------------------------------ 03
NB3 = [
md("""# 03 · Descripteurs de forme / contour
Calculés sur le masque normalisé (`src/shapevision/descriptors_shape.py`). Tous sans dimension ⇒ invariants à l'échelle et à la translation.

| Descripteur | Formule | Interprétation | Invariance rotation | Limite |
|---|---|---|---|---|
| circularity | 4πA / P² | 1 = disque | oui | sensible au bruit de contour (périmètre lissé, σ = 2 px) |
| aspect_ratio | min(w,h)/max(w,h) du rectangle d'aire minimale | allongement | oui | indépendant de l'orientation, mais grossier |
| solidity | A / aire(enveloppe convexe) | creux / concavités | oui | insensible aux concavités fines |
| convexity | P(enveloppe) / P | rugosité du contour | oui | corrélée à la circularité |
| rectangularity | A / aire du rectangle minimal | ressemblance à un rectangle | oui | – |
| eccentricity | √(1 − λ₂/λ₁) | allongement (moments d'ordre 2) | oui | redondante avec aspect_ratio ? (testé ci-dessous) |
| hu1…hu7 | log₁₀ \\|Huᵢ\\| | forme globale | oui (+ miroir : signe ignoré) | hu6, hu7 numériquement instables |

Divisions par zéro : `_safe_div` renvoie une valeur par défaut ; valeurs non finies ⇒ `InvalidShapeError`."""),
code("""from shapevision.index import ShapeIndex
idx = ShapeIndex.load(INDEX_DIR)
from shapevision.features import FEATURE_NAMES
S = pd.DataFrame(idx.shape, columns=FEATURE_NAMES["shape"], index=idx.names); S.insert(0, "classe", idx.labels)
print("Exemples (une image par classe) :")
S.groupby("classe").head(1).round(3)"""),
md("## Distribution par classe (pouvoir discriminant visuel)"),
code("""fig, axs = plt.subplots(2, 3, figsize=(14, 7))
for ax, f in zip(axs.ravel(), ["circularity", "aspect_ratio", "solidity", "convexity", "rectangularity", "eccentricity"]):
    S.boxplot(column=f, by="classe", ax=ax, rot=45); ax.set_title(f); ax.set_xlabel("")
plt.suptitle(""); plt.tight_layout(); plt.show()"""),
md("## Redondance : matrice de corrélation\nOn cherche des descripteurs quasi colinéaires (|r| élevé) pour justifier leur conservation ou leur retrait."),
code("""C = S.drop(columns="classe").corr()
fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(C))); ax.set_xticklabels(C.columns, rotation=90); ax.set_yticks(range(len(C))); ax.set_yticklabels(C.columns); ax.grid(False)
plt.colorbar(im); plt.show()
pairs = [(a, b, C.loc[a, b]) for i, a in enumerate(C.columns) for b in C.columns[i+1:] if abs(C.loc[a, b]) >= 0.9]
print("Paires |r| ≥ 0.9 :", [(a, b, round(v, 2)) for a, b, v in pairs] or "aucune")"""),
md("## Invariances : test numérique sur une image réelle\nOn applique à `camel-10` une mise à l'échelle ×0,5, une translation et une rotation de 90°, puis on mesure l'écart des descripteurs."),
code("""from shapevision.features import extract_features
g = cv2.imread(str(DATA_DIR / "camel-10.jpg"), 0)
def feats(img): return extract_features(img).shape
base = feats(g)
small = feats(cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
shift = feats(np.pad(g, ((40, 0), (60, 0))))
rot = feats(np.ascontiguousarray(np.rot90(g)))
T = pd.DataFrame({"base": base, "écart échelle ×0.5": small - base, "écart translation": shift - base, "écart rotation 90°": rot - base}, index=FEATURE_NAMES["shape"])
T.round(4)"""),
md("## Pouvoir discriminant (rapport de Fisher univarié)"),
code("""lab = np.array(idx.labels); X = idx.shape; gm = X.mean(0)
fisher = {f: sum((lab == c).sum() * (X[lab == c, j].mean() - gm[j]) ** 2 for c in set(lab)) / sum(((X[lab == c, j] - X[lab == c, j].mean()) ** 2).sum() for c in set(lab))
          for j, f in enumerate(FEATURE_NAMES["shape"])}
fs = pd.Series(fisher).sort_values(ascending=False)
fs.plot.barh(figsize=(6, 4), color="#2c7fb8").invert_yaxis(); plt.title("Rapport de Fisher (inter/intra-classe)"); plt.show()"""),
md("## Observations (générées)"),
code("""print("• Descripteur le plus discriminant :", fs.index[0], f"({fs.iloc[0]:.1f}) ; le moins :", fs.index[-1], f"({fs.iloc[-1]:.2f}).")
print("• Paires fortement corrélées (|r|≥0.9) :", [(a, b, round(float(v), 2)) for a, b, v in pairs] or "aucune")
print("• Écart max (toutes features) — échelle ×0.5 : %.3f | translation : %.5f | rotation 90° : %.5f" % (np.abs(small-base).max(), np.abs(shift-base).max(), np.abs(rot-base).max()))
top = sorted(zip(FEATURE_NAMES["shape"], np.abs(small-base)), key=lambda x: -x[1])[:3]
print("• Features les plus sensibles au changement d'échelle (discrétisation du contour) :", [(n, round(float(v), 3)) for n, v in top])"""),
]

# ------------------------------------------------------------------ 04
NB4 = [
md("""# 04 · Descripteurs de squelette
Squelette fin par amincissement (Zhang) du masque normalisé 256 px, puis **élagage adaptatif des épines** (`src/shapevision/descriptors_skeleton.py`).

| Descripteur | Définition | Interprétation | Limite |
|---|---|---|---|
| skel_length_norm | longueur pondérée (1 / √2) / √A | élancement global | dépend de l'amincissement |
| n_endpoints | pixels de nombre de croisements CN = 1 | extrémités de membres | sensible aux épines (d'où l'élagage) |
| n_branchpoints | amas de pixels CN ≥ 3 | bifurcations | idem |
| n_components | composantes 8-connexes du squelette | nombre de parties | ≈ 1 sur ce dataset (peu informatif) |
| mean_branch_len / max_branch_len | longueur des segments / √A | structure des branches | dépend de la segmentation aux jonctions |
| mean_radius_norm | moyenne de la transformée de distance sur S / √A | épaisseur | – |
| radius_cv | écart-type / moyenne du rayon | variation d'épaisseur | – |

**Épine** : branche terminale dont le dépassement (longueur − rayon du disque inscrit à la jonction) est < 4 % de 256 px. Un simple seuil de longueur ne suffit pas : une petite bosse de contour crée une épine qui court jusqu'à l'axe médian."""),
code("""from shapevision.config import SkeletonParams
from shapevision.preprocessing import preprocess
from shapevision.descriptors_skeleton import compute_skeleton, skeleton_descriptors
names = ["apple-1", "bat-10", "camel-10", "bird-12", "children-1", "classic-12"]
fig, axs = plt.subplots(2, len(names), figsize=(3 * len(names), 6.3))
rows = []
for j, n in enumerate(names):
    pre = preprocess(DATA_DIR / f"{n}.jpg"); m = pre.normalized
    for i, (prune, t) in enumerate([(None, "sans élagage"), (0.04, "élagage 4 %")]):
        sk = compute_skeleton(m, SkeletonParams(prune_ratio=prune), 256); v = skeleton_descriptors(m, sk)
        rgb = np.dstack([m * .35] * 3); rgb[cv2.dilate(sk.astype(np.uint8), np.ones((3, 3))).astype(bool)] = (1, .55, .1)
        axs[i, j].imshow(rgb); axs[i, j].axis("off"); axs[i, j].set_title(f"{n} · {t}\\nend={int(v['n_endpoints'])} br={int(v['n_branchpoints'])}", fontsize=9)
        rows.append({"image": n, "élagage": t, **{k: round(x, 3) for k, x in v.items()}})
plt.tight_layout(); plt.show()
pd.DataFrame(rows)"""),
md("## Effet de l'élagage sur toute la base"),
code("""from shapevision.config import DATA_DIR
rows = []
for f in sorted(DATA_DIR.glob("*.jpg")):
    m = preprocess(f).normalized
    a = skeleton_descriptors(m, compute_skeleton(m, SkeletonParams(prune_ratio=None), 256)); b = skeleton_descriptors(m, compute_skeleton(m, SkeletonParams(), 256))
    rows.append({"file": f.name, "classe": f.name.split("-")[0], "end_brut": a["n_endpoints"], "end_elague": b["n_endpoints"], "br_brut": a["n_branchpoints"], "br_elague": b["n_branchpoints"]})
E = pd.DataFrame(rows)
G = E.groupby("classe")[["end_brut", "end_elague", "br_brut", "br_elague"]].mean().round(2); G"""),
code("""from shapevision.index import ShapeIndex
from shapevision.features import FEATURE_NAMES
idx = ShapeIndex.load(INDEX_DIR)
K = pd.DataFrame(idx.skeleton, columns=FEATURE_NAMES["skeleton"]); K["classe"] = idx.labels
fig, axs = plt.subplots(2, 4, figsize=(15, 7))
for ax, f in zip(axs.ravel(), FEATURE_NAMES["skeleton"]):
    K.boxplot(column=f, by="classe", ax=ax, rot=45); ax.set_title(f); ax.set_xlabel("")
plt.suptitle(""); plt.tight_layout(); plt.show()"""),
md("## Invariance (échelle ×0,5, translation, rotation 90°) et redondance"),
code("""from shapevision.features import extract_features
g = cv2.imread(str(DATA_DIR / "camel-10.jpg"), 0)
f = lambda im: extract_features(im).skeleton
base = f(g)
T = pd.DataFrame({"base": base, "écart échelle ×0.5": f(cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)) - base,
                  "écart translation": f(np.pad(g, ((40, 0), (60, 0)))) - base, "écart rotation 90°": f(np.ascontiguousarray(np.rot90(g))) - base}, index=FEATURE_NAMES["skeleton"])
print(T.round(3))
C = K.drop(columns="classe").corr(); pairs = [(a, b, round(C.loc[a, b], 2)) for i, a in enumerate(C.columns) for b in C.columns[i+1:] if abs(C.loc[a, b]) >= 0.8]
print("\\nPaires |r| ≥ 0.8 :", pairs or "aucune")"""),
md("## Observations (générées)"),
code("""print("• Élagage : extrémités moyennes", round(E.end_brut.mean(), 2), "→", round(E.end_elague.mean(), 2), "; branchements", round(E.br_brut.mean(), 2), "→", round(E.br_elague.mean(), 2), ".")
print("• Composantes du squelette : valeurs distinctes =", [float(x) for x in sorted(K.n_components.unique())], "(descripteur quasi constant ⇒ apport nul après standardisation).")
print("• Classe au squelette le plus ramifié (branchements moyens) :", K.groupby("classe").n_branchpoints.mean().idxmax(), "; la moins ramifiée :", K.groupby("classe").n_branchpoints.mean().idxmin())
print("• Dispersion intra-classe : coefficient de variation moyen de skel_length_norm =", round((K.groupby('classe').skel_length_norm.std() / K.groupby('classe').skel_length_norm.mean()).mean(), 3))
print("• Paires redondantes (|r|≥0.8) :", [(a, b, float(c)) for a, b, c in pairs] or "aucune")"""),
]

# ------------------------------------------------------------------ 05
NB5 = [
md("""# 05 · Recherche d'images similaires
Moteur : `SearchEngine` (`src/shapevision/search.py`).
1. Le **scaler (z-score)** est ajusté **uniquement sur l'index de référence**, puis appliqué tel quel aux requêtes (aucune statistique de la requête n'y entre).
2. Distances : euclidienne, Manhattan (et cosinus en complément).
3. Si la requête appartient à la base (même nom **et** mêmes caractéristiques), elle est **exclue** des résultats.
4. Ex-aequo départagés par l'ordre de l'index (déterministe)."""),
code("""from shapevision.index import ShapeIndex
from shapevision.search import SearchEngine
idx = ShapeIndex.load(INDEX_DIR)
print(len(idx), "images indexées | dimensions : shape", idx.shape.shape, "| skeleton", idx.skeleton.shape)
eng = SearchEngine(idx, "shape", "euclidean")
print("Le scaler est ajusté sur l'index :", np.allclose(eng.scaler.mean, idx.shape.mean(0)))"""),
code("""def show(query, kind, metric="euclidean", k=5, source=None):
    e = SearchEngine(idx, kind, metric)
    hits = e.search_image(source if source is not None else DATA_DIR / query, k, query_name=query)
    qlab = query.split("-")[0]
    fig, axs = plt.subplots(1, k + 1, figsize=(2.3 * (k + 1), 2.8))
    axs[0].imshow(cv2.imread(str(DATA_DIR / query), 0), cmap="gray"); axs[0].set_title(f"REQUÊTE\\n{query}", fontsize=9, color="navy")
    for ax, h in zip(axs[1:], hits):
        ax.imshow(cv2.imread(str(DATA_DIR / h.name), 0), cmap="gray"); ok = h.label == qlab
        ax.set_title(f"#{h.rank} {h.name}\\nd={h.distance:.3f}", fontsize=8, color="green" if ok else "red")
    for ax in axs: ax.axis("off")
    plt.suptitle(f"{kind} · {metric} · Top-{k}", y=1.02); plt.show()
    return hits
for q in ["apple-3.jpg", "bat-7.jpg"]:
    for kind in ["shape", "skeleton", "combined"]:
        show(q, kind)"""),
md("## La requête est bien exclue de ses résultats"),
code("""hits = SearchEngine(idx, "combined", "euclidean").search_image(DATA_DIR / "camel-5.jpg", 20, query_name="camel-5.jpg")
print("Requête dans les 20 résultats ?", "camel-5.jpg" in [h.name for h in hits], "| nombre de résultats :", len(hits))
print("Requête externe (autre nom, même image) → retrouvée au rang 1 :", SearchEngine(idx, "shape").search_image(DATA_DIR / "camel-5.jpg", 1, query_name="copie.jpg")[0])"""),
md("## Requête externe transformée (hors base)\nOn charge `bell-5`, on la réduit de moitié et on la tourne de 90° : l'image n'appartient pas à la base."),
code("""g = cv2.imread(str(DATA_DIR / "bell-5.jpg"), 0)
ext = np.ascontiguousarray(np.rot90(cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)))
e = SearchEngine(idx, "shape", "manhattan"); hits = e.search_image(ext, 10)
print("Classes des 10 résultats :", [h.label for h in hits])
print("Distances :", [round(h.distance, 3) for h in hits])"""),
md("## Comparaison Euclidienne vs Manhattan sur une requête"),
code("""rows = []
for metric in ["euclidean", "manhattan", "cosine"]:
    hs = SearchEngine(idx, "combined", metric).search_image(DATA_DIR / "chopper-04.jpg", 10, query_name="chopper-04.jpg")
    rows.append({"distance": metric, "P@10": np.mean([h.label == "chopper" for h in hs]), "top-5": [h.name for h in hs[:5]]})
pd.DataFrame(rows)"""),
md("## Observations (générées)"),
code("""P = {}
for kind in ["shape", "skeleton", "combined"]:
    hs = SearchEngine(idx, kind).search_image(DATA_DIR / "bat-7.jpg", 10, query_name="bat-7.jpg"); P[kind] = np.mean([h.label == "bat" for h in hs])
print("• Précision@10 de la requête bat-7 :", {k: round(float(v), 2) for k, v in P.items()}, "(un seul exemple : voir le notebook 06 pour l'évaluation sur toutes les requêtes).")
print("• La requête n'apparaît jamais dans ses résultats ; le scaler reste inchangé après requête :", np.allclose(eng.scaler.mean, idx.shape.mean(0)))"""),
]

# ------------------------------------------------------------------ 06
NB6 = [
md("""# 06 · Expériences comparatives et évaluation
**Protocole (leave-one-out, sans fuite).** Pour chaque image requête *i* : (1) elle est retirée de la base, (2) le scaler est **ré-ajusté sur les N−1 autres**, (3) on classe les N−1 images, (4) pertinence = même étiquette.
**Métriques.** Precision@K, Recall@K (K ∈ {5, 10, 20}), AP et MAP (moyenne des AP sur les requêtes), + MAP macro (moyenne par classe), R-precision, Top-1.
**Cas particuliers.** `car-01` (singleton) n'a aucune image pertinente : Precision/Recall sont indéfinies ⇒ exclue des requêtes (reste dans la base comme distracteur). Les classes à 19/20 images ont au plus 18/19 pertinentes : **Precision@20 ne peut pas atteindre 1** (plafond ≈ 0,95).
**Plancher.** Un classement aléatoire (200 essais, graine 0) fournit une référence calculée."""),
code("""S = pd.read_csv(RESULTS_DIR / "evaluation_summary.csv"); B = pd.read_csv(RESULTS_DIR / "evaluation_random_baseline.csv")
print("Plancher aléatoire :", B.round(4).to_dict("records")[0])
S[["kind", "metric", "P@5", "P@10", "P@20", "R@5", "R@10", "R@20", "MAP", "macro_MAP", "top1", "n_queries"]].round(3)"""),
code("""from IPython.display import Image, display
for f in ["map_comparison.png", "precision_recall_at_k.png", "ap_per_class.png"]: display(Image(filename=str(RESULTS_DIR / "figures" / f)))"""),
md("## Par classe (euclidienne)"),
code("""PC = pd.read_csv(RESULTS_DIR / "evaluation_per_class.csv")
PC[PC.metric == "euclidean"].pivot(index="class", columns="kind", values="AP")[["shape", "skeleton", "combined"]].round(3)"""),
md("## Requêtes les plus difficiles (combiné, euclidienne)"),
code("""PQ = pd.read_csv(RESULTS_DIR / "evaluation_per_query.csv")
q = PQ[(PQ.kind == "combined") & (PQ.metric == "euclidean")]
q.sort_values("AP").head(8)[["file", "AP", "P@5", "P@10", "top1"]].round(3)"""),
md("## Matrice de confusion du premier voisin (combiné, euclidienne, leave-one-out strict)"),
code("""from shapevision.index import ShapeIndex
from shapevision.distances import Standardizer, distances_to
idx = ShapeIndex.load(INDEX_DIR); X = idx.matrix("combined"); lab = np.array(idx.labels); cls = sorted(set(lab))
M = pd.DataFrame(0, index=cls, columns=cls)
for i in range(len(X)):
    o = np.arange(len(X)) != i; Z = Standardizer.fit(X[o]).transform(X); d = distances_to(Z[i], Z[o], "euclidean")
    M.loc[lab[i], lab[o][np.argsort(d, kind="stable")[0]]] += 1
M"""),
md("## Ablations (quelles familles apportent quoi ?)"),
code("""A = pd.read_csv(RESULTS_DIR / "ablation_summary.csv"); A[["variant", "n_features", "P@10", "R@10", "MAP", "macro_MAP"]].round(3)"""),
md("## Robustesse : évaluation dédupliquée et choix du scaler"),
code("""D = pd.read_csv(RESULTS_DIR / "evaluation_dedup_summary.csv"); SS = pd.read_csv(RESULTS_DIR / "scaler_sensitivity.csv")
cmp = S.merge(D, on=["kind", "metric"], suffixes=("", "_dedup"))[["kind", "metric", "MAP", "MAP_dedup", "P@10", "P@10_dedup"]]
cmp["ΔMAP"] = cmp.MAP_dedup - cmp.MAP; print(cmp.round(4).to_string(index=False)); print(); print(SS.round(4).to_string(index=False))"""),
md("## Observations (générées)"),
code("""best = S.sort_values("MAP", ascending=False).iloc[0]
print(f"• Meilleure configuration (MAP) : {best.kind} / {best.metric} = {best.MAP:.3f} (plancher aléatoire {B.MAP.iloc[0]:.3f}).")
for kind in ["shape", "skeleton", "combined"]:
    r = S[S.kind == kind]; print(f"• {kind:9s} : MAP {r.MAP.min():.3f}–{r.MAP.max():.3f} selon la distance ; meilleure distance = {r.sort_values('MAP').iloc[-1].metric}.")
e = S[S.metric == "euclidean"].set_index("kind")
print(f"• Euclidienne : forme {e.loc['shape','MAP']:.3f} | squelette {e.loc['skeleton','MAP']:.3f} | combiné {e.loc['combined','MAP']:.3f} → la concaténation " + ("améliore" if e.loc['combined','MAP'] > e.loc['shape','MAP'] else "n'améliore pas") + " le MAP par rapport à la forme seule.")
m = S[S.metric == "manhattan"].set_index("kind"); print(f"• Manhattan : forme {m.loc['shape','MAP']:.3f} | combiné {m.loc['combined','MAP']:.3f} ; P@5 combiné {m.loc['combined','P@5']:.3f} vs forme {m.loc['shape','P@5']:.3f}.")
c = PC[(PC.metric == 'euclidean') & (PC.kind == 'combined')].set_index('class').AP; print("• Classes les plus faciles :", c.sort_values(ascending=False).head(3).round(3).to_dict(), "| les plus difficiles :", c.sort_values().head(3).round(3).to_dict())
ch = PC[(PC.metric == 'euclidean') & (PC['class'] == 'children')].set_index('kind').AP; print("• Classe children (silhouettes quasi identiques) : AP forme", round(ch['shape'], 3), "vs combiné", round(ch['combined'], 3), "→ le squelette ajoute du bruit quand la forme suffit.")
print("• Déduplication : ΔMAP max =", round(cmp['ΔMAP'].abs().max(), 4), "(effet faible des copies miroir/rotation). Scaler global vs strict : ΔMAP max =", round(SS.groupby('kind').MAP.apply(lambda s: abs(s.max() - s.min())).max(), 4), ".")
print("• Ablation : géométrie seule", round(A.set_index('variant').loc['shape_geometry_only', 'MAP'], 3), "vs Hu seul", round(A.set_index('variant').loc['shape_hu_only', 'MAP'], 3), "; forme sans redondances (9 desc.)", round(A.set_index('variant').loc['shape_reduced_no_redundant', 'MAP'], 3), "vs forme complète (13 desc.)", round(S[(S.kind=='shape')&(S.metric=='euclidean')].MAP.iloc[0], 3), "; squelette topologique seul", round(A.set_index('variant').loc['skeleton_topology_only', 'MAP'], 3), "vs métrique seul", round(A.set_index('variant').loc['skeleton_metric_only', 'MAP'], 3), ".")"""),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--execute", action="store_true"); a = ap.parse_args()
    NB.mkdir(exist_ok=True)
    for name, cells in [("01_dataset_analysis", NB1), ("02_preprocessing", NB2), ("03_shape_descriptors", NB3),
                        ("04_skeleton_descriptors", NB4), ("05_search", NB5), ("06_comparative_experiments", NB6)]:
        save(name, cells, a.execute)
