"""Figures du diagnostic du dataset : planche-contact, vue d'ensemble, anomalies.

Sorties : results/figures/{contact_sheet_all,dataset_overview,anomalies}.png
"""
import _bootstrap  # noqa: F401
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shapevision.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(RESULTS_DIR / "dataset_diagnostic.csv")
df["k"] = df.file.str.extract(r"-(\d+)\.").astype(int)
df = df.sort_values(["class", "k"])


def crop(name: str, size: int, label: str | None = None, pad: int = 2) -> np.ndarray:
    g = cv2.imread(str(DATA_DIR / name), 0)
    ys, xs = np.where(g > 127)
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = (size - 2 * pad) / max(g.shape)
    g = cv2.resize(g, (max(1, int(g.shape[1] * s)), max(1, int(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    c = np.full((size, size), 60, np.uint8)
    c[pad:pad + g.shape[0], pad:pad + g.shape[1]] = g
    if label:
        c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
        cv2.putText(c, label, (4, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return c


# 1) planche-contact (1 ligne = 1 classe)
rows = []
for _, gp in df.groupby("class"):
    tiles = [crop(f, 72) for f in gp.file]
    tiles += [np.full((72, 72), 30, np.uint8)] * (20 - len(tiles))
    rows.append(np.hstack(tiles))
cv2.imwrite(str(FIGURES_DIR / "contact_sheet_all.png"), np.vstack(rows))

# 2) vue d'ensemble
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
c = df["class"].value_counts().sort_index()
ax[0].bar(c.index, c.values, color=["#c0392b" if v != 20 else "#2c7fb8" for v in c.values])
ax[0].set_title("Images par classe (déséquilibre)"); ax[0].tick_params(axis="x", rotation=45)
ax[1].scatter(df.width, df.height, c=pd.factorize(df["class"])[0], cmap="tab10", s=14)
ax[1].set_xlabel("largeur"); ax[1].set_ylabel("hauteur"); ax[1].set_title("Dimensions des images")
df.boxplot(column="pct_fg", by="class", ax=ax[2], rot=45); ax[2].set_title("% de pixels objet par classe"); plt.suptitle("")
plt.tight_layout(); plt.savefig(FIGURES_DIR / "dataset_overview.png", dpi=110); plt.close(fig)

# 3) anomalies : car-01 vs classic/carriage/camel (même échelle), bird-11/12, bat-18, chopper-17
top = np.hstack([crop(n, 300, n) for n in ("car-01.jpg", "classic-12.jpg", "carriage-01.jpg", "camel-2.jpg")])
def full(n):
    g = cv2.imread(str(DATA_DIR / n), 0); s = 300 / max(g.shape)
    g = cv2.resize(g, (int(g.shape[1] * s), int(g.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
    c = np.full((300, 300), 90, np.uint8); c[:g.shape[0], :g.shape[1]] = g
    c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR); cv2.putText(c, n, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1); return c
bot = np.hstack([full(n) for n in ("bird-11.jpg", "bird-12.jpg", "bat-18.jpg", "chopper-17.jpg")])
cv2.imwrite(str(FIGURES_DIR / "anomalies.png"), np.vstack([top, bot]))
print("figures écrites dans", FIGURES_DIR)
