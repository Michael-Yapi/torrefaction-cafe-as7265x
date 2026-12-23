"""Figures du mémoire. Échelle cohérente, libellés français, décimales avec virgule."""
import pickle, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize
from commun import *

BLEU, GRIS, ENCRE, SEC = "#257de0", "#c9c8c4", "#1b1b1a", "#5c5b57"
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9994",
                     "axes.labelcolor": ENCRE, "xtick.color": ENCRE, "ytick.color": SEC, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e7e6e2", "grid.linewidth": .8, "savefig.dpi": 200})
fr = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
def fin(n): plt.savefig(FIG / n, bbox_inches="tight", facecolor="white"); plt.close()

S = pd.read_csv(RES / "selection_canaux.csv"); T = pd.read_csv(RES / "partage_principal.csv"); P = pickle.load(open(RES / "predictions.pkl", "rb"))
NOMS = {"Random Forest": ("fig4", "Importance (Gini)"), "Lasso L1": ("fig5", "Moyenne des |coefficients|"), "ANOVA": ("fig6", "Score F"), "SVM linéaire L1": ("fig7", "Moyenne des |coefficients|"), "RFE": ("fig8", "Rang inversé (plus haut = meilleur)")}
for n, (f, lab) in NOMS.items():
    v = S.set_index("canal")[n].sort_values(ascending=False, kind="stable"); top = set(v.index[:K])
    fig, ax = plt.subplots(figsize=(8, 3.7)); ax.bar(range(18), v, width=.72, color=[BLEU if c in top else GRIS for c in v.index])
    ax.set_xticks(range(18), [c.replace(" nm", "") for c in v.index]); ax.tick_params(axis="x", length=0); ax.grid(axis="x", visible=False)
    ax.set_xlabel("Canal (nm)"); ax.set_ylabel(lab); ax.yaxis.set_major_formatter(fr)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLEU), plt.Rectangle((0, 0), 1, 1, color=GRIS)], ["8 canaux retenus", "Canaux non retenus"], frameon=False, loc="upper right" , bbox_to_anchor=(1, 1.12), ncol=2)
    fin(f + ".png")

# Fig. 9 : exactitude et intervalle de Wilson
V = T[T.selection == "Vote 2/5"].set_index("modele").loc[MODELES]
fig, ax = plt.subplots(figsize=(7.5, 3)); yy = np.arange(4)[::-1]; e = V.exactitude * 100
ax.hlines(yy, V.ic_bas * 100, V.ic_haut * 100, color=BLEU, lw=2.5); ax.plot(e, yy, "o", ms=10, color=BLEU, mec="white", mew=2)
for a, b, h in zip(e, yy, V.ic_haut * 100): ax.text(h + .5, b, f"{a:.0f} %", va="center", color=ENCRE)
ax.set_yticks(yy, MODELES); ax.tick_params(axis="y", colors=ENCRE, length=0); ax.set_xlim(80, 102); ax.set_xticks([80, 85, 90, 95, 100]); ax.set_ylim(-.6, 3.6); ax.grid(axis="y", visible=False)
ax.set_xlabel("Exactitude sur les 100 échantillons de test (%), axe commençant à 80 %"); fin("fig9.png")

# Fig. 10 : ROC macro
fig, ax = plt.subplots(figsize=(6.4, 5)); Y = label_binarize(P["y"], classes=range(4)); g = np.linspace(0, 1, 1001)
for m, c, st in zip(MODELES, ["#257de0", "#e8703a", "#1f9e77", "#7a57c9"], ["-", "--", "-.", ":"]):
    pb = P["sortie"]["Vote 2/5", m][1]; t = np.mean([np.interp(g, *roc_curve(Y[:, k], pb[:, k])[:2]) for k in range(4)], 0)
    ax.plot(np.r_[0, g], np.r_[0, t], c=c, ls=st, lw=2, label=f"{m} (AUC = {V.auc[m]:.3f})".replace(".", ","))
ax.plot([0, 1], [0, 1], c="#9a9994", lw=1); ax.text(.62, .56, "Hasard (AUC = 0,5)", color=SEC, fontsize=10)
ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs"); ax.xaxis.set_major_formatter(fr); ax.yaxis.set_major_formatter(fr); ax.legend(frameon=False, loc="lower right"); fin("fig10.png")

# Fig. 11 : matrice de confusion du modèle retenu
M = confusion_matrix(P["y"], P["sortie"]["Vote 2/5", "Random Forest"][0]); cm = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#1c5cab"])
fig, ax = plt.subplots(figsize=(5.4, 4.6)); ax.imshow(M, cmap=cm); ax.grid(False)
for i in range(4):
    for j in range(4): ax.text(j, i, M[i, j], ha="center", va="center", fontsize=14, color="white" if M[i, j] > M.max() / 2 else ENCRE)
ax.set_xticks(range(4), CLASSES); ax.set_yticks(range(4), CLASSES); ax.tick_params(length=0, colors=ENCRE); ax.set_xlabel("Classe prédite"); ax.set_ylabel("Classe réelle")
ax.set_xticks(np.arange(3) + .5, minor=True); ax.set_yticks(np.arange(3) + .5, minor=True); ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0); [s.set_visible(False) for s in ax.spines.values()]; fin("fig11.png")

# Fig. 3 : pipeline
fig, ax = plt.subplots(figsize=(11, 5.6)); ax.set(xlim=(0, 100), ylim=(0, 56)); ax.axis("off")
C = [("1. Données", ["398 échantillons\n18 canaux (410 à 940 nm)", "4 classes définies par l'indice\nAgtron (seuils 30, 50 et 70)", "Partage stratifié 75/25 :\n298 entraînement, 100 test"]),
     ("2. Sélection", ["Standardisation calculée sur\nl'entraînement seulement", "5 méthodes, 8 canaux chacune :\nRandom Forest, Lasso L1,\nANOVA, SVM linéaire L1, RFE", "Vote : canal gardé s'il est\nretenu par au moins 2 méthodes"]),
     ("3. Classification", ["4 algorithmes : KNN, SVM,\nRandom Forest, Gradient Boosting", "GridSearch, validation croisée\nstratifiée à 5 plis ; sélection\nrefaite dans chaque pli", "Essais complémentaires :\ninteractions, fusion de classes"]),
     ("4. Évaluation", ["Test : exactitude, IC de Wilson,\nF1-Score, AUC,\nmatrice de confusion", "20 partages aléatoires répétés", "Lots séparés et origine de café\nabsente de l'entraînement"])]
for i, (t, bl) in enumerate(C):
    x = i * 25.3 + .4; ax.add_patch(FancyBboxPatch((x, 48), 22.6, 6, boxstyle="round,pad=0,rounding_size=.8", fc="#1c5cab", ec="none")); ax.text(x + 11.3, 51, t, color="white", ha="center", va="center", fontsize=13, weight="bold")
    for k, s in enumerate(bl):
        ax.add_patch(FancyBboxPatch((x, 33 - k * 15.5), 22.6, 12.5, boxstyle="round,pad=0,rounding_size=.8", fc="#f4f8fd", ec="#9dbfe8")); ax.text(x + 11.3, 39.25 - k * 15.5, s, ha="center", va="center", fontsize=8.4, color=ENCRE, linespacing=1.4)
    if i < 3: ax.add_patch(FancyArrowPatch((x + 22.8, 51), (x + 25.1, 51), arrowstyle="-|>", mutation_scale=12, color="#1c5cab"))
fin("fig3.png")
