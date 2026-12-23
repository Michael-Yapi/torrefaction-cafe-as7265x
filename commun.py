"""Données, classes, sélection et modèles communs à toutes les expériences."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")
ICI = Path(__file__).parent
RES, FIG = ICI / "resultats", ICI / "figures"
GRAINE, K = 42, 8
CLASSES = ["Clair", "Moyen", "Foncé", "Très foncé"]
SELECTEURS = ["Random Forest", "Lasso L1", "ANOVA", "SVM linéaire L1", "RFE"]
MODELES = ["KNN", "SVM", "Random Forest", "Gradient Boosting"]
GRILLES = {
    "KNN": {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"], "metric": ["euclidean", "manhattan"]},
    "SVM": {"C": [0.1, 1, 10, 100], "gamma": [1, 0.1, 0.01, "scale"], "kernel": ["rbf"]},
    "Random Forest": {"n_estimators": [100, 200, 300], "max_depth": [10, 20, None], "min_samples_split": [2, 5]},
    "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1, 0.2], "max_depth": [3, 5]},
}


def charger():
    d = pd.read_csv(next((ICI / "donnees").glob("*.csv")))
    canaux = [c for c in d.columns if c.endswith(" nm")]
    # Clair >= 70 ; Moyen [50 ; 70[ ; Foncé [30 ; 50[ ; Très foncé < 30
    y = 3 - np.digitize(d["Agtron value"], [30, 50, 70])
    return d, canaux, y


def creer(nom, p):
    if nom == "KNN":
        return KNeighborsClassifier(**p)
    if nom == "SVM":
        return SVC(random_state=GRAINE, **p)
    if nom == "Random Forest":
        return RandomForestClassifier(random_state=GRAINE, **p)
    return GradientBoostingClassifier(random_state=GRAINE, **p)


def scores_selection(X, y):
    """Score de chaque canal (plus grand = meilleur). X doit être l'entraînement standardisé."""
    lasso = OneVsRestClassifier(LogisticRegression(l1_ratio=1, solver="liblinear", C=1, random_state=GRAINE, max_iter=5000)).fit(X, y)
    rang = RFE(SVC(kernel="linear", C=1), n_features_to_select=K, step=1).fit(X, y).ranking_
    return {
        "Random Forest": RandomForestClassifier(100, random_state=GRAINE).fit(X, y).feature_importances_,
        "Lasso L1": np.abs(np.vstack([e.coef_ for e in lasso.estimators_])).mean(0),
        "ANOVA": f_classif(X, y)[0],
        "SVM linéaire L1": np.abs(LinearSVC(penalty="l1", dual=False, C=0.1, random_state=GRAINE, max_iter=10000).fit(X, y).coef_).mean(0),
        "RFE": rang.max() - rang + 1.0,
    }


def ensembles(X, y):
    """Indices des canaux retenus par chaque sélecteur et par chaque seuil de vote."""
    s = scores_selection(X, y)
    e = {n: np.sort(np.argsort(-v, kind="stable")[:K]) for n, v in s.items()}
    votes = np.zeros(X.shape[1], int)
    for v in list(e.values()):
        votes[v] += 1
    for t in range(1, 6):
        e[f"Vote {t}/5"] = np.where(votes >= t)[0]
    e["18 canaux"] = np.arange(X.shape[1])
    return e, s, votes


def preparer(X, y, tr, te):
    sc = StandardScaler().fit(X[tr])
    a, b = sc.transform(X[tr]), sc.transform(X[te])
    return a, b, ensembles(a, y[tr])


def regler(X, y, tr, quels, modeles=MODELES, plis=5):
    """GridSearch : standardisation ET sélection refaites dans chaque pli de validation croisée."""
    cv = [(tr[i], tr[j]) for i, j in StratifiedKFold(plis, shuffle=True, random_state=GRAINE).split(tr, y[tr])]
    P = [(i, j, *preparer(X, y, i, j)) for i, j in cv]
    out = {}
    for q in quels:
        for m in modeles:
            best = (-1, None)
            for p in ParameterGrid(GRILLES[m]):
                sc = [accuracy_score(y[j], creer(m, p).fit(a[:, e[0][q]], y[i]).predict(b[:, e[0][q]])) if len(e[0][q]) else 0 for i, j, a, b, e in P]
                if np.mean(sc) > best[0] + 1e-12:
                    best = (np.mean(sc), p)
            out[q, m] = best
    return out


def probas(clf, m, p, Xtr, ytr, Xte):
    if m != "SVM":
        return clf.predict_proba(Xte)
    from sklearn.calibration import CalibratedClassifierCV
    return CalibratedClassifierCV(creer(m, p), ensemble=False, cv=StratifiedKFold(5, shuffle=True, random_state=GRAINE)).fit(Xtr, ytr).predict_proba(Xte)


def wilson(k, n, z=1.959964):
    p = k / n
    c, r = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / (1 + z * z / n), (c + r) / (1 + z * z / n)


def mesures(yt, pr, pb=None):
    k = int((yt == pr).sum())
    b, h = wilson(k, len(yt))
    r = {"justes": k, "n": len(yt), "exactitude": k / len(yt), "ic_bas": b, "ic_haut": h, "f1_macro": f1_score(yt, pr, average="macro")}
    if pb is not None:
        r["auc"] = roc_auc_score(yt, pb, multi_class="ovr", average="macro")
    return r
