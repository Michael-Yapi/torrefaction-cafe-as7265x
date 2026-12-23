"""Tests des limites : SMOTE, empilement, taille, limites des classes, intensité, lots, prédiction de l'Agtron.

Même protocole que 2_repetitions.py : 20 partages stratifiés (graines 0 à 19), sélection par vote 2/5
et réglage refaits sur chaque entraînement. Résultats : resultats/limites.csv
"""
import sys
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from commun import *

d, canaux, y = charger(); X = d[canaux].values; ag = d["Agtron value"].values
I = np.arange(len(y)); RF, V = "Random Forest", "Vote 2/5"
ORIGINES = sorted(d.Label.unique())


def couper(cible, graine):
    return train_test_split(I, test_size=0.25, stratify=cible, random_state=graine)


def reconstituer_lots(ecart):
    """Lignes consécutives de même origine dont l'Agtron varie de `ecart` points au plus."""
    return ((d.Label != d.Label.shift()) | (d["Agtron value"].diff().abs() > ecart)).cumsum().values


def smote(A, z, graine, k=5):
    """SMOTE (Chawla et al., 2002) : crée des mesures entre deux voisines d'une même classe."""
    alea = np.random.default_rng(graine); n = np.bincount(z); U, W = [A], [z]
    for c in np.unique(z):
        manque = n.max() - n[c]; C = A[z == c]
        if manque:
            voisins = NearestNeighbors(n_neighbors=k + 1).fit(C).kneighbors(C)[1][:, 1:]
            i = alea.integers(len(C), size=manque); j = voisins[i, alea.integers(k, size=manque)]
            U.append(C[i] + alea.random((manque, 1)) * (C[j] - C[i])); W.append(np.full(manque, c))
    return np.vstack(U), np.concatenate(W)


def apprendre(cible, tr, modeles=(RF,)):
    sc = StandardScaler().fit(X[tr]); a = sc.transform(X[tr]); s = ensembles(a, cible[tr])[0][V]
    reg = regler(X, cible, tr, [V], list(modeles)); p = {m: reg[V, m][1] for m in modeles}
    f = creer(RF, p[RF]).fit(a[:, s], cible[tr])
    return lambda Z: f.predict(sc.transform(Z)[:, s]), sc, s, p


def methodes(proto, num, tr, te):
    """Random Forest seul, avec SMOTE, empilement des quatre modèles, puis variations d'intensité et Agtron."""
    predire, sc, s, p = apprendre(y, tr, MODELES); a, b = sc.transform(X[tr])[:, s], sc.transform(X[te])[:, s]
    g = num if isinstance(num, int) else GRAINE; juste = lambda q: (q == y[te]).mean(); R = []
    R.append(("methode", RF + " seul", proto, num, juste(predire(X[te]))))
    R.append(("methode", RF + " avec SMOTE", proto, num, juste(creer(RF, p[RF]).fit(*smote(a, y[tr], g)).predict(b))))
    pile = StackingClassifier([(m, creer(m, p[m])) for m in MODELES], LogisticRegression(max_iter=5000), cv=StratifiedKFold(5, shuffle=True, random_state=GRAINE))
    R.append(("methode", "Empilement des 4 modèles", proto, num, juste(pile.fit(a, y[tr]).predict(b))))
    r = RandomForestRegressor(200, random_state=GRAINE).fit(a, ag[tr]).predict(b)
    R += [("agtron", "erreur moyenne", proto, num, mean_absolute_error(ag[te], r)), ("agtron", "R2", proto, num, r2_score(ag[te], r))]
    if proto == "partages":
        alea = np.random.default_rng(g)
        for v in (2, 5, 10):  # chaque mesure de test est multipliée par un facteur proche de 1
            R.append(("intensite", v, proto, num, np.mean([juste(predire(X[te] * (1 + alea.normal(0, v / 100, (len(te), 1))))) for _ in range(10)])))
    return R


def taille(n, g):
    tr, te = couper(y, g); q = train_test_split(tr, train_size=n, stratify=y[tr], random_state=g)[0]
    return [("taille", n, "partages", g, (apprendre(y, q)[0](X[te]) == y[te]).mean())]


def limites_classes(e, g):
    z = 3 - np.digitize(ag, [30 + e, 50 + e, 70 + e]); tr, te = couper(z, g)
    return [("limites des classes", e, "partages", g, (apprendre(z, tr)[0](X[te]) == z[te]).mean())]


def regle_lots(e, g):
    lots = reconstituer_lots(e); cv = StratifiedGroupKFold(4, shuffle=True, random_state=g).split(X, y, lots)
    return [("regle des lots", e, lots.max(), g, np.mean([(apprendre(y, i)[0](X[j]) == y[j]).mean() for i, j in cv]))]


T = [delayed(methodes)("partages", g, *couper(y, g)) for g in range(20)]
T += [delayed(methodes)("lots", k, i, j) for k, (i, j) in enumerate(StratifiedGroupKFold(4, shuffle=True, random_state=GRAINE).split(X, y, reconstituer_lots(4)))]
T += [delayed(methodes)("origine", o, I[d.Label != o], I[d.Label == o]) for o in ORIGINES]
T += [delayed(regle_lots)(e, g) for e in (2, 4, 6, 8) for g in range(5)]
T += [delayed(taille)(n, g) for n in (50, 100, 200) for g in range(20)]
T += [delayed(limites_classes)(e, g) for e in (-5, -2, 2, 5) for g in range(20)]
R = pd.DataFrame([z for r in Parallel(16)(T) for z in r], columns=["test", "valeur", "protocole", "essai", "resultat"])
R.to_csv(RES / "limites.csv", index=False)
print(R.groupby(["test", "valeur", "protocole"], sort=False)["resultat"].agg(["mean", "std", "min", "count"]).round(4).to_string())
