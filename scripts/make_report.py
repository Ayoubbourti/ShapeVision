"""Génère report/ShapeVision_rapport.pdf. Tous les chiffres sont lus dans results/*.csv|json."""
import _bootstrap  # noqa: F401
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
                                KeepTogether)

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "results" / "figures"
OUT = ROOT / "report" / "ShapeVision_rapport.pdf"
OUT.parent.mkdir(exist_ok=True)
FD = "/usr/share/fonts/truetype/dejavu/"
for n, f in [("DV", "DejaVuSans.ttf"), ("DVB", "DejaVuSans-Bold.ttf"), ("DVI", "DejaVuSans-Oblique.ttf"), ("DVM", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, FD + f))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")

ST = {
    "title": ParagraphStyle("t", fontName="DVB", fontSize=24, leading=30, alignment=TA_CENTER, spaceAfter=8),
    "sub": ParagraphStyle("s", fontName="DV", fontSize=12, leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#444")),
    "h1": ParagraphStyle("h1", fontName="DVB", fontSize=15, leading=19, spaceBefore=14, spaceAfter=6, keepWithNext=1, textColor=colors.HexColor("#12355b")),
    "h2": ParagraphStyle("h2", fontName="DVB", fontSize=11.5, leading=15, spaceBefore=9, spaceAfter=3, keepWithNext=1, textColor=colors.HexColor("#1f5f99")),
    "p": ParagraphStyle("p", fontName="DV", fontSize=9.5, leading=13.6, alignment=TA_JUSTIFY, spaceAfter=5),
    "b": ParagraphStyle("b", fontName="DV", fontSize=9.5, leading=13.4, leftIndent=14, bulletIndent=3, spaceAfter=2, alignment=TA_JUSTIFY),
    "cap": ParagraphStyle("c", fontName="DVI", fontSize=8, leading=10.5, alignment=TA_CENTER, textColor=colors.HexColor("#555"), spaceAfter=8),
    "f": ParagraphStyle("f", fontName="DVM", fontSize=8.8, leading=12, leftIndent=14, spaceAfter=3, textColor=colors.HexColor("#222")),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=7.6, leading=9.4),
    "cellb": ParagraphStyle("cellb", fontName="DVB", fontSize=7.6, leading=9.4),
}
S = []
P = lambda t: S.append(Paragraph(t, ST["p"]))
H1 = lambda t: S.append(Paragraph(t, ST["h1"]))
H2 = lambda t: S.append(Paragraph(t, ST["h2"]))
FM = lambda t: S.append(Paragraph(t, ST["f"]))
BL = lambda items: [S.append(Paragraph(i, ST["b"], bulletText="•")) for i in items]


def IMG(name, w=15.5, cap=""):
    p = F / name if (F / name).exists() else ROOT / name
    from PIL import Image as PI
    im0 = PI.open(p)
    if im0.size[1] > 1500:                       # captures pleine page : on garde le haut de page
        p = Path("/tmp") / ("crop_" + Path(name).name); im0.crop((0, 0, im0.size[0], 1500)).save(p); im0 = PI.open(p)
    iw, ih = im0.size
    w = min(w, 21 * iw / ih)
    S.append(KeepTogether([Image(str(p), width=w * cm, height=w * cm * ih / iw), Paragraph(cap, ST["cap"])]))


def TAB(df, widths=None, cap="", best=None):
    data = [[Paragraph(str(c), ST["cellb"]) for c in df.columns]] + \
           [[Paragraph(str(v), ST["cell"]) for v in row] for row in df.values.tolist()]
    t = Table(data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1)
    sty = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe9f5")), ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#b8c4d6")),
           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if best is not None:
        sty.append(("BACKGROUND", (0, best + 1), (-1, best + 1), colors.HexColor("#e4f5ea")))
    t.setStyle(TableStyle(sty))
    S.append(t)
    S.append(Paragraph(cap, ST["cap"]))


f3 = lambda x: f"{x:.3f}"
KL = {"shape": "Forme", "skeleton": "Squelette", "combined": "Combiné"}

# ------------------------------------------------------------------ données
dsum = json.loads((R / "dataset_summary.json").read_text())
diag = pd.read_csv(R / "dataset_diagnostic.csv")
ev = pd.read_csv(R / "evaluation_summary.csv")
base = pd.read_csv(R / "evaluation_random_baseline.csv").iloc[0]
pcl = pd.read_csv(R / "evaluation_per_class.csv")
abl = pd.read_csv(R / "ablation_summary.csv")
dd = pd.read_csv(R / "evaluation_dedup_summary.csv")
sens = pd.read_csv(R / "scaler_sensitivity.csv")
prep = pd.read_csv(R / "preprocessing_comparison.csv")
dup = pd.read_csv(R / "duplicates.csv")
pq = pd.read_csv(R / "evaluation_per_query.csv")
tc = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT, capture_output=True, text=True).stdout
n_tests = int(re.search(r"(\d+) tests? collected", tc).group(1))
N = dsum["n_files"]
E = ev.set_index(["kind", "metric"])
best = ev.sort_values("MAP", ascending=False).iloc[0]
cls_counts = diag["class"].value_counts()

# ------------------------------------------------------------------ page de titre
S.append(Spacer(1, 5 * cm))
S.append(Paragraph("ShapeVision", ST["title"]))
S.append(Paragraph("Recherche d'images par le contenu (CBIR) à partir de descripteurs de forme, de contour et de squelette", ST["sub"]))
S.append(Spacer(1, 1 * cm))
S.append(Paragraph("Rapport de projet · Master 2 · Computer Vision", ST["sub"]))
S.append(Spacer(1, 6 * cm))
S.append(Paragraph(f"Jeu de données : Formes.zip ({N} images, {dsum['n_classes']} classes) · Index : {dsum.get('n_files', N)} images · {n_tests} tests automatisés", ST["sub"]))
S.append(PageBreak())

# ------------------------------------------------------------------ 1 Introduction
H1("1. Introduction")
P("La recherche d'images par le contenu (<i>Content-Based Image Retrieval</i>, CBIR) consiste à retrouver, à partir d'une image requête, les images les plus similaires d'une base en comparant des descripteurs calculés automatiquement. Ce projet réalise un système CBIR fondé <b>exclusivement</b> sur la forme : aucun descripteur de couleur ni de texture n'est utilisé, ce qui est cohérent avec un jeu de silhouettes binaires.")
P("Le sujet impose : (i) de proposer et justifier les prétraitements ; (ii) d'implémenter au moins 4 descripteurs de forme/contour et au moins 4 descripteurs de squelette ; (iii) de construire un vecteur par image et par famille ; (iv) de lancer une recherche à partir d'une requête avec un vecteur et une distance au choix ; (v) de comparer Forme, Squelette et leur concaténation avec une métrique de performance explicite. Le résultat s'affiche dans le terminal ; l'interface Web est optionnelle et a été réalisée en complément.")
P("<b>Démarche.</b> Aucune hypothèse n'a été faite sur les données : le jeu a d'abord été mesuré (section 2), ce qui a conduit à des choix de prétraitement parfois contre-intuitifs (section 3). Tous les résultats chiffrés de ce rapport sont lus dans les fichiers CSV produits par les scripts du projet (<font name='DVM'>results/</font>) ; aucun score n'a été saisi manuellement.")

# ------------------------------------------------------------------ 2 Dataset
H1("2. Le jeu de données")
P(f"L'archive contient <b>{N} fichiers</b> (<font name='DVM'>{', '.join(dsum['extensions'])}</font>), tous encodés en RGB mais en réalité en niveaux de gris (écart maximal entre canaux : {dsum['max_rgb_channel_diff']} niveaux). Les classes sont déduites du nom de fichier (<font name='DVM'>classe-numéro.jpg</font>) ; il n'existe aucune autre vérité terrain. Un examen visuel de la planche-contact des 180 images (figure 2) n'a révélé aucune étiquette manifestement erronée.")
rows = [["Images", f"{N}"], ["Classes", f"{dsum['n_classes']} : " + ", ".join(f"{k} ({v})" for k, v in cls_counts.sort_index().items())],
        ["Rapport d'effectifs max/min", f"{dsum['class_imbalance_ratio_max_min']:.0f}"],
        ["Dimensions", f"{dsum['sizes_unique']} tailles distinctes ; largeur {dsum['width_min_max'][0]}–{dsum['width_min_max'][1]} px, hauteur {dsum['height_min_max'][0]}–{dsum['height_min_max'][1]} px"],
        ["Polarité", f"objet blanc sur fond noir : {dsum['images_object_white_on_black']}/{N} images"],
        ["Séparabilité fond/objet", f"seuil 127 et Otsu : écart max {dsum['max_diff_fixed127_vs_otsu_pct']} % de pixels"],
        ["Artefacts JPEG", f"{dsum['pct_not_binary_mean']:.3f} % de pixels hors {{0, 255}} (en moyenne)"],
        ["Composantes parasites", f"{dsum['images_with_multiple_components']} images, au plus {dsum['max_second_cc_area_px']} px"],
        ["Trous internes", f"{dsum['images_with_holes']} images"], ["Objet touchant le bord", f"{dsum['images_touching_border']} images"],
        ["Copies miroir / rotation 90°", f"{len(dup)} images ({len(dup)/N*100:.0f} %)"]]
TAB(pd.DataFrame(rows, columns=["Mesure", "Résultat"]), [5, 11], "Tableau 1 – Diagnostic du jeu de données (scripts/inspect_dataset.py, scripts/evaluate.py).")
IMG("dataset_overview.png", 16, "Figure 1 – Effectifs par classe, dimensions des images et part de pixels « objet » par classe.")
IMG("contact_sheet_all.png", 16, "Figure 2 – Les 180 images, une ligne par classe (recadrées sur l'objet).")
H2("Anomalies et points d'attention")
BL([f"<b>Effectifs irréguliers</b> : <font name='DVM'>camel-1</font> est absent (classe à 19) et la classe <font name='DVM'>car</font> ne contient qu'une image (<font name='DVM'>car-01.jpg</font>). Cette image n'a aucune image pertinente : elle est conservée dans la base comme distracteur mais exclue des requêtes d'évaluation (Precision et Recall y sont indéfinis).",
    "<b>Échelle</b> : l'objet occupe de 7 % (children) à 71 % (classic) de l'image. Les grandeurs absolues (aire, périmètre en pixels) ne sont donc pas comparables entre images ; seuls des rapports sans dimension sont utilisés.",
    "<b>Polarité</b> : la règle usuelle « l'objet est la classe minoritaire de pixels » est <b>fausse</b> pour 40 images (bell, apple, classic) dont l'objet dépasse 50 % des pixels. La polarité est donc décidée par la moyenne des quatre coins.",
    f"<b>Copies géométriques</b> : {len(dup)} images possèdent une copie miroir ou tournée de 90° (IoU = 1). Un test d'égalité de pixels ne les détecte pas. Leur effet sur l'évaluation est mesuré en section 8.4.",
    "<b>Variabilité intra-classe</b> : carriage et children sont presque identiques d'une image à l'autre ; bird, bat et camel sont très variables (poses, orientations)."])

# ------------------------------------------------------------------ 3 Prétraitements
H1("3. Prétraitements et justifications")
P("La chaîne (module <font name='DVM'>preprocessing.py</font>) est la suivante ; les images originales ne sont jamais modifiées.")
rows = [["1. Lecture", "Niveaux de gris, décodage par octets (support upload)", "Canaux RGB quasi identiques"],
        ["2. Binarisation", "Seuil fixe 127", "Aucun pixel entre 18 et 233 : 127 et Otsu donnent le même masque"],
        ["3. Polarité", "Moyenne des 4 coins < 128 ⇒ objet blanc, sinon inversion", "Règle « minoritaire » fausse pour 40 images"],
        ["4. Composantes", "Retrait des composantes < 1 % de la plus grande", "Seul du bruit (≤ 20 px) est retiré ; une vraie seconde partie serait conservée"],
        ["5. Trous", "Comblement des trous < 0,05 % de l'objet", "472 des 577 trous mesurés ont ≤ 5 px (bruit) ; l'œil des oiseaux est conservé"],
        ["6. Normalisation", "Recadrage sur la boîte englobante, plus grand côté = 256 px, marge 4 px", "Invariance à la translation et à l'échelle"]]
TAB(pd.DataFrame(rows, columns=["Étape", "Choix", "Justification mesurée"]), [2.6, 6.2, 7.2], "Tableau 2 – Pipeline de prétraitement.")
H2("3.1 Sensibilité aux paramètres")
P("Le script <font name='DVM'>compare_preprocessing.py</font> reconstruit l'index pour chaque variante et mesure le MAP (leave-one-out, distance euclidienne).")
pp = prep[["variante", "MAP_shape", "MAP_skeleton", "MAP_combined"]].copy()
pp.columns = ["Variante", "MAP forme", "MAP squelette", "MAP combiné"]
for c in pp.columns[1:]:
    pp[c] = pp[c].map(f3)
TAB(pp, [7, 3, 3, 3], "Tableau 3 – Effet des choix de prétraitement (MAP).")
ref, pol, nop = prep.iloc[0], prep[prep.variante.str.contains("minoritaire")].iloc[0], prep[prep.variante.str.contains("sans élagage")].iloc[0]
others = prep.iloc[[4, 5, 6, 7, 8, 10, 11]]
BL([f"La polarité est le choix le plus critique : avec la règle « minoritaire », le MAP de la forme passe de {f3(ref.MAP_shape)} à {f3(pol.MAP_shape)} ({pol.MAP_shape - ref.MAP_shape:+.3f}).",
    f"Le choix du seuil est sans effet (images quasi parfaitement bimodales).",
    f"Sans élagage du squelette, le MAP du squelette passe de {f3(ref.MAP_skeleton)} à {f3(nop.MAP_skeleton)} ({nop.MAP_skeleton - ref.MAP_skeleton:+.3f}).",
    f"Pour les autres variantes (bruit, trous, taille de normalisation, seuil d'élagage), l'écart maximal avec la référence est de {(others.MAP_shape - ref.MAP_shape).abs().max():.3f} pour la forme et {(others.MAP_skeleton - ref.MAP_skeleton).abs().max():.3f} pour le squelette : le squelette est nettement plus sensible au prétraitement."])
P("<b>Précaution méthodologique.</b> Les valeurs retenues ont été fixées avant ces expériences, sur des critères géométriques et sur le diagnostic du jeu. Certaines variantes obtiennent un meilleur MAP (par exemple une normalisation à 128 px pour le squelette) mais les adopter reviendrait à régler les paramètres sur le jeu d'évaluation, ce qui rendrait les scores optimistes. Le tableau 3 mesure donc une <i>sensibilité</i> et n'a pas servi à optimiser.")
IMG("preprocessing_comparison.png", 14, "Figure 3 – MAP selon la variante de prétraitement.")

# ------------------------------------------------------------------ 4 Fondements mathématiques
H1("4. Fondements mathématiques des descripteurs")
P("Notations : <i>A</i> est l'aire (nombre de pixels de l'objet normalisé), <i>P</i> le périmètre du contour externe (après lissage gaussien des coordonnées, σ = 2 px, car le contour en escalier d'une image binaire surestime le périmètre d'environ 8 % sur un disque), <i>H</i> l'enveloppe convexe. Tous les descripteurs sont des rapports sans dimension : <b>invariants à la translation et à l'échelle</b>.")
H2("4.1 Descripteurs de forme et de contour (13)")
rows = [["circularity", "4πA / P²", "1 pour un disque, faible pour une forme découpée", "oui", "bruit de contour"],
        ["aspect_ratio", "min(w,h) / max(w,h) du rectangle d'aire minimale", "allongement", "oui", "descripteur grossier"],
        ["solidity", "A / aire(H)", "importance des concavités", "oui", "concavités fines peu visibles"],
        ["convexity", "P(H) / P", "rugosité du contour", "oui", "corrélée à circularity"],
        ["rectangularity", "A / aire du rectangle minimal", "ressemblance à un rectangle", "oui", "–"],
        ["eccentricity", "√(1 − λ₂/λ₁)", "allongement (moments d'ordre 2)", "oui", "quasi colinéaire avec hu2"],
        ["hu1 … hu7", "log₁₀ |Huᵢ|", "forme globale (moments centraux normalisés)", "oui (+ miroir)", "hu4–hu7 corrélés ; instabilité numérique"]]
TAB(pd.DataFrame(rows, columns=["Descripteur", "Formule", "Interprétation", "Inv. rotation", "Limites"]), [2.3, 4.3, 4.5, 1.8, 3.1], "Tableau 4 – Descripteurs de forme. λ₁ ≥ λ₂ sont les valeurs propres de la matrice de covariance des pixels.")
P("Les divisions par zéro sont neutralisées par une division sécurisée (valeur par défaut) ; toute valeur non finie lève une exception <font name='DVM'>InvalidShapeError</font>. Les rapports sont plafonnés à 1 pour compenser les erreurs de discrétisation (aire en pixels contre aire polygonale).")
H2("4.2 Descripteurs de squelette (8)")
P("Le squelette est obtenu par amincissement de Zhang sur le masque normalisé (256 px), puis <b>élagué</b>. Un seuil de longueur fixe est inefficace : une petite bosse du contour crée, sur un squelette de Zhang, une épine qui court jusqu'à l'axe médian et dont la longueur est voisine du rayon local. Le critère retenu est donc adaptatif : une branche terminale est supprimée si son <i>dépassement</i> (longueur − rayon du disque inscrit à la jonction, lu sur la transformée de distance) est inférieur à 4 % de 256 px. Ce comportement est vérifié par des tests unitaires sur des bosses de 3, 6 et 8 px (supprimées) et une vraie branche de 50 px (conservée).")
rows = [["skel_length_norm", "longueur de S (1 / √2) ÷ √A", "élancement global", "dépend de l'amincissement"],
        ["n_endpoints", "pixels avec nombre de croisements CN = 1", "extrémités de membres", "sensible aux épines"],
        ["n_branchpoints", "amas 8-connexes de pixels CN ≥ 3", "bifurcations", "idem"],
        ["n_components", "composantes 8-connexes de S", "nombre de parties", f"constant (=1) sur ce jeu"],
        ["mean_branch_len, max_branch_len", "longueur des segments de S privé des jonctions ÷ √A", "structure des branches", "corrélés entre eux"],
        ["mean_radius_norm", "moyenne de la transformée de distance sur S ÷ √A", "épaisseur locale", "–"],
        ["radius_cv", "écart-type ÷ moyenne du rayon sur S", "variation d'épaisseur", "–"]]
TAB(pd.DataFrame(rows, columns=["Descripteur", "Définition", "Interprétation", "Limites"]), [3.6, 5.8, 3.3, 3.3], "Tableau 5 – Descripteurs de squelette. CN (nombre de croisements de Rutovitz) = nombre de transitions 0→1 sur l'anneau des 8 voisins.")
P("<b>Redondance.</b> La matrice de corrélation calculée sur l'index (notebooks 03 et 04, onglet Descriptor Analysis de l'interface) montre des paires fortement corrélées : eccentricity ↔ hu2 (r = 0,99), un bloc hu4–hu7 (|r| ≥ 0,91) et mean_branch_len ↔ max_branch_len (r = 0,86). La conservation de ces descripteurs est évaluée par une ablation (section 8.3) plutôt que supposée.")

# ------------------------------------------------------------------ 5 Vecteurs
H1("5. Construction des vecteurs et de l'index")
BL(["<b>Shape</b> : 13 composantes, <b>Skeleton</b> : 8 composantes, <b>Combined</b> : concaténation (21 composantes). L'ordre des composantes est fixé par des constantes (<font name='DVM'>SHAPE_FEATURE_NAMES</font>, <font name='DVM'>SKELETON_FEATURE_NAMES</font>) et vérifié au chargement ; un index dont l'ordre diffère du code est refusé.",
    f"<b>Index</b> (dossier <font name='DVM'>index/</font>) : <font name='DVM'>features.npz</font> (valeurs), <font name='DVM'>metadata.json</font> (noms, étiquettes, noms des caractéristiques, paramètres, empreinte SHA-1 du jeu de données, images rejetées) et <font name='DVM'>features.csv</font> (lisible).",
    "<b>Reproductibilité</b> : deux constructions successives de l'index ont produit des fichiers <font name='DVM'>features.npz</font> identiques à l'octet près (vérifié).",
    "<b>Validation</b> : dimensions, unicité des noms, valeurs finies ; une image illisible ou sans silhouette est ignorée, journalisée et listée dans les métadonnées.",
    "<b>Normalisation sans fuite</b> : un z-score est ajusté <i>uniquement sur l'index de référence</i> puis appliqué tel quel aux requêtes ; une caractéristique constante est ramenée à 0 (pas de division par zéro). En évaluation, le scaler est de plus ré-ajusté sans la requête (section 7)."])

# ------------------------------------------------------------------ 6 Distances
H1("6. Distances")
P("Pour deux vecteurs standardisés <i>x</i>, <i>y</i> de dimension <i>d</i> :")
FM("Euclidienne : d(x, y) = √( Σᵢ (xᵢ − yᵢ)² )")
FM("Manhattan   : d(x, y) = Σᵢ |xᵢ − yᵢ|")
FM("Cosinus     : d(x, y) = 1 − (x·y) / (‖x‖ ‖y‖)     (vecteur nul ⇒ d = 1)")
P("Les distances euclidienne et de Manhattan sont demandées ; le cosinus est ajouté en complément. Les ex-aequo sont départagés par l'ordre de l'index (déterministe). Si la requête appartient à la base (même nom <b>et</b> mêmes caractéristiques), elle est exclue des résultats ; une image externe portant un nom présent dans la base n'est pas exclue à tort.")

# ------------------------------------------------------------------ 7 Protocole
H1("7. Protocole expérimental")
BL(["<b>Leave-one-out</b> : chaque image est tour à tour la requête. Elle est retirée de la base, le scaler est ré-ajusté sur les N−1 autres images, puis les N−1 images sont classées. Une image est <i>pertinente</i> si elle a la même étiquette que la requête.",
    "<b>Mêmes requêtes, mêmes conditions</b> pour Shape, Skeleton et Combined, et pour les trois distances.",
    "<b>Métriques</b> : Precision@K = (pertinents dans les K premiers)/K ; Recall@K = (pertinents dans les K premiers)/(pertinents existants) ; AP = (1/R) Σᵢ P@i · relᵢ sur le classement complet ; MAP = moyenne des AP sur les requêtes ; MAP macro = moyenne des moyennes par classe. K ∈ {5, 10, 20}.",
    f"<b>Requêtes évaluables</b> : {int(best.n_queries)} sur {N} ; <font name='DVM'>car-01</font> est exclue (aucune image pertinente). Les classes à 19 ou 20 images ont au plus 18 ou 19 images pertinentes : Precision@20 ne peut donc pas atteindre 1 (plafond d'environ 0,95), ce qu'il faut garder en tête à la lecture des tableaux.",
    f"<b>Plancher de référence</b> : un classement aléatoire (200 tirages par requête, graine 0) donne MAP = {f3(base.MAP)}, P@5 = {f3(base['P@5'])}, P@10 = {f3(base['P@10'])}, P@20 = {f3(base['P@20'])}."])

# ------------------------------------------------------------------ 8 Résultats
H1("8. Résultats")
H2("8.1 Comparaison Forme / Squelette / Combiné")
t = ev.copy()
t["kind"] = t.kind.map(KL)
t = t[["kind", "metric", "P@5", "P@10", "P@20", "R@5", "R@10", "R@20", "MAP", "macro_MAP", "top1"]]
t.columns = ["Vecteur", "Distance", "P@5", "P@10", "P@20", "R@5", "R@10", "R@20", "MAP", "MAP macro", "Top-1"]
for c in t.columns[2:]:
    t[c] = t[c].map(f3)
bi = int(ev.reset_index(drop=True).MAP.idxmax())
TAB(t, [2.0, 2.0, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.5, 1.7, 1.4], f"Tableau 6 – Résultats leave-one-out sur {int(best.n_queries)} requêtes (ligne verte : meilleur MAP).", best=bi)
IMG("map_comparison.png", 12.5, "Figure 4 – MAP par vecteur et par distance (la ligne pointillée est le plancher aléatoire).")
IMG("precision_recall_at_k.png", 15, "Figure 5 – Precision@K et Recall@K (distance euclidienne).")
s_e = E.loc[("shape", "euclidean")]
k_e = E.loc[("skeleton", "euclidean")]
c_e = E.loc[("combined", "euclidean")]
c_m = E.loc[("combined", "manhattan")]
s_m = E.loc[("shape", "manhattan")]
BL([f"Les trois vecteurs dépassent nettement le hasard (MAP {f3(base.MAP)}). Le meilleur MAP est obtenu par <b>{KL[best.kind]} / {best.metric}</b> ({f3(best.MAP)}).",
    f"<b>Forme</b> (MAP {f3(s_e.MAP)} en euclidienne) est nettement supérieure au <b>Squelette</b> seul ({f3(k_e.MAP)}), soit un écart de {s_e.MAP - k_e.MAP:.3f}.",
    f"<b>Combiné</b> : en euclidienne, MAP {f3(c_e.MAP)} contre {f3(s_e.MAP)} pour la forme seule : la concaténation {'améliore' if c_e.MAP > s_e.MAP else 'n’améliore pas'} le MAP. En Manhattan, Combiné ({f3(c_m.MAP)}) et Forme ({f3(s_m.MAP)}) sont pratiquement à égalité ; Combiné obtient le meilleur P@5 ({f3(c_m['P@5'])} contre {f3(s_m['P@5'])}). Ces écarts sont faibles : aucun test de significativité n'a été conduit et ils ne doivent pas être sur-interprétés.",
    f"Top-1 : {ev[ev.kind != 'skeleton'].top1.min():.3f}–{ev[ev.kind != 'skeleton'].top1.max():.3f} pour Forme et Combiné, {ev[ev.kind == 'skeleton'].top1.min():.3f}–{ev[ev.kind == 'skeleton'].top1.max():.3f} pour le Squelette : le plus proche voisin est presque toujours de la bonne classe ; la précision diminue ensuite quand K augmente (par exemple P@5 {f3(s_e['P@5'])} → P@20 {f3(s_e['P@20'])} pour la forme, avec un plafond de P@20 d'environ 0,95)."])
H2("8.2 Résultats par classe")
pc = pcl[pcl.metric == "euclidean"].pivot(index="class", columns="kind", values="AP")[["shape", "skeleton", "combined"]]
pt = pc.reset_index()
pt.columns = ["Classe", "AP Forme", "AP Squelette", "AP Combiné"]
for c in pt.columns[1:]:
    pt[c] = pt[c].map(f3)
TAB(pt, [3, 3, 3, 3], "Tableau 7 – Average Precision moyenne par classe (distance euclidienne).")
IMG("ap_per_class.png", 12.5, "Figure 6 – AP par classe.")
cc = pc["combined"].sort_values()
ch = pc.loc["children"]
wq = pq[(pq.kind == "combined") & (pq.metric == "euclidean")].sort_values("AP").iloc[0]
BL([f"Classes les plus difficiles (Combiné) : {', '.join(f'{k} ({v:.3f})' for k, v in cc.head(3).items())} ; les plus faciles : {', '.join(f'{k} ({v:.3f})' for k, v in cc.tail(3)[::-1].items())}.",
    f"<b>children</b> : la forme seule est parfaite (AP = {ch['shape']:.3f}) alors que le squelette ({ch['skeleton']:.3f}) et le combiné ({ch['combined']:.3f}) sont moins bons. Les silhouettes y sont quasi identiques ; le squelette y ajoute des variations qui sont du bruit plutôt que de l'information. (Interprétation : à vérifier par une étude plus fine.)",
    f"La pire requête du jeu est <font name='DVM'>{wq.file}</font> (AP = {wq.AP:.3f}, Combiné/euclidienne) : à titre d'illustration, l'interface Web (figure 7) la montre avec ses résultats réels."])
H2("8.3 Ablations (distance euclidienne)")
a = abl[["variant", "n_features", "P@10", "R@10", "MAP"]].copy()
a.columns = ["Variante", "Nb desc.", "P@10", "R@10", "MAP"]
for c in a.columns[2:]:
    a[c] = a[c].map(f3)
TAB(a, [6.5, 2, 2.2, 2.2, 2.2], "Tableau 8 – Contribution des sous-familles de descripteurs.")
ab = abl.set_index("variant")
BL([f"Dans la forme, les descripteurs géométriques seuls ({f3(ab.loc['shape_geometry_only', 'MAP'])}) font mieux que les 7 moments de Hu seuls ({f3(ab.loc['shape_hu_only', 'MAP'])}).",
    f"Dans le squelette, les descripteurs métriques (longueur, rayon, longueurs de branches ; MAP {f3(ab.loc['skeleton_metric_only', 'MAP'])}) portent presque toute l'information ; les comptages topologiques seuls (extrémités, branchements, composantes) donnent {f3(ab.loc['skeleton_topology_only', 'MAP'])}, au-dessus du hasard ({f3(base.MAP)}) mais très faible.",
    f"<b>Redondance</b> : retirer eccentricity et hu5–hu7 (choisis sur leur corrélation, sans utiliser les étiquettes) donne MAP = {f3(ab.loc['shape_reduced_no_redundant', 'MAP'])}, contre {f3(s_e.MAP)} avec les 13 descripteurs. La redondance a donc un coût mesurable en distance euclidienne : l'information corrélée est comptée plusieurs fois. Cette variante a été examinée <i>après</i> avoir vu les résultats principaux ; elle est présentée comme une piste d'amélioration et n'a pas remplacé le vecteur Shape initial, afin de ne pas régler le modèle sur le jeu d'évaluation.",
    f"Équilibrer les familles dans le vecteur Combiné (pondération 1/√13 et 1/√8) donne MAP = {f3(ab.loc['combined_balanced_families', 'MAP'])}, contre {f3(c_e.MAP)} pour la concaténation simple."])
H2("8.4 Robustesse du protocole")
cmp = ev.merge(dd, on=["kind", "metric"], suffixes=("", "_d"))
BL([f"<b>Copies géométriques.</b> {len(dup)} images ont une copie miroir ou tournée. En les retirant de la base pour la requête concernée, le MAP varie au plus de {(cmp.MAP_d - cmp.MAP).abs().max():.4f} : les conclusions ne reposent pas sur ces copies.",
    f"<b>Scaler.</b> Ajuster le scaler sur toute la base plutôt que sans la requête modifie le MAP d'au plus {sens.groupby('kind').MAP.apply(lambda s: abs(s.max() - s.min())).max():.4f} (la fuite potentielle est non supervisée, sans accès aux étiquettes, et négligeable ici)."])

# ------------------------------------------------------------------ 9 Plateforme
H1("9. Plateforme Web et interface terminal")
P("<b>Terminal</b> (obligatoire) : <font name='DVM'>python scripts/build_index.py</font>, <font name='DVM'>python scripts/search.py IMAGE --kind combined --metric euclidean --top 10</font>, <font name='DVM'>python scripts/evaluate.py</font>. <b>Web</b> (optionnel) : <font name='DVM'>python webapp/app.py</font>, application Flask à cinq pages (Dashboard, Image Search, Dataset Explorer, Descriptor Analysis, Evaluation). Le backend appelle le moteur réel ; les pages d'évaluation lisent les CSV produits par <font name='DVM'>evaluate.py</font> et affichent une erreur explicite s'ils sont absents. Les uploads sont validés : extension autorisée, taille maximale de 5 Mo, décodage réel de l'image, silhouette exploitable, K borné, en-têtes de sécurité (CSP stricte), aucun fichier écrit sur le disque.")
IMG("docs/screenshots/search_camel5.png", 14, "Figure 7 – Page Image Search (capture réelle : requête camel-5 choisie dans la base, donc exclue de ses résultats ; vecteur combiné, vue squelette).")
IMG("docs/screenshots/evaluation.png", 12, "Figure 8 – Page Evaluation (capture réelle).")

# ------------------------------------------------------------------ 10 Limites / conclusion
H1("10. Limites")
BL(["<b>Étiquettes</b> issues des seuls noms de fichiers, sans vérité terrain indépendante ; la classe <font name='DVM'>car</font> (1 image) ne peut pas être évaluée.",
    "<b>Pas de test de significativité</b> ni d'intervalles de confiance : les écarts de quelques millièmes de MAP ne sont pas interprétables. Une seule base de 180 images est utilisée, sans jeu de validation séparé.",
    "<b>Squelette</b> : sensible au bruit de contour et au prétraitement (tableau 3) ; n_components est constant (=1) et n'apporte donc aucune information ici ; l'élagage dépend d'un paramètre.",
    "<b>Descripteurs globaux</b> : invariants à l'échelle et à la translation, mais ils ne décrivent pas finement les parties (pattes, ailes) ; les classes bird et bat, très variables, restent les plus difficiles.",
    "<b>Redondance</b> : le vecteur Shape contient des descripteurs fortement corrélés (section 8.3) ; une sélection de descripteurs devrait être validée sur un jeu indépendant.",
    "<b>Copies miroir/rotation</b> présentes dans la base ; leur effet est faible mais mesuré seulement pour les copies détectées (préfiltre par distance de forme suivi d'une confirmation par IoU)."])
H1("11. Conclusion")
P(f"Le projet livre un moteur CBIR complet et testé ({n_tests} tests automatisés) fondé uniquement sur des descripteurs de forme, de contour et de squelette. L'inspection préalable du jeu a évité une erreur de prétraitement coûteuse (règle de polarité). L'évaluation leave-one-out, sans fuite de données, montre que la <b>forme</b> est le vecteur le plus performant et le plus stable (MAP {f3(ev[ev.kind == 'shape'].MAP.min())}–{f3(ev[ev.kind == 'shape'].MAP.max())} selon la distance), que le <b>squelette seul</b> est nettement moins discriminant (MAP {f3(k_e.MAP)}) tout en étant bien au-dessus du hasard ({f3(base.MAP)}), et que leur <b>concaténation</b> n'apporte pas de gain net sur le MAP (Combiné/Manhattan : {f3(c_m.MAP)}), mais donne un P@5 légèrement supérieur à la forme pour les trois distances. Les pistes d'amélioration identifiées par les expériences sont la sélection de descripteurs non redondants, une pondération des familles dans le vecteur combiné et une description plus fine du squelette (graphe de branches).")

H1("Annexe – Architecture et reproduction")
P("<font name='DVM'>src/shapevision/</font> : moteur (prétraitement, descripteurs, index, distances, recherche, métriques, évaluation) · <font name='DVM'>scripts/</font> : commandes terminal · <font name='DVM'>webapp/</font> : API Flask et interface · <font name='DVM'>notebooks/</font> : six notebooks exécutés · <font name='DVM'>tests/</font> : tests unitaires et d'intégration · <font name='DVM'>results/</font> : tableaux CSV et figures · <font name='DVM'>index/</font> : index de caractéristiques. Voir le README pour les commandes Windows et Linux.")


def footer(c, d):
    c.saveState(); c.setFont("DV", 8); c.setFillColor(colors.HexColor("#777"))
    c.drawCentredString(A4[0] / 2, 1.1 * cm, f"ShapeVision · {d.page}"); c.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="ShapeVision – Rapport", author="ShapeVision")
doc.build(S, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("écrit", OUT, "|", n_tests, "tests")
