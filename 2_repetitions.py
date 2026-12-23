"""Robustesse : 20 partages stratifiés (réglage refait à chaque fois), lots, origine laissée de côté, témoin à un canal."""
import sys
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from commun import *

d, canaux, y = charger(); X = d[canaux].values; ag = d["Agtron value"]
Q = ["Vote 1/5", "Vote 2/5", "Vote 3/5", "18 canaux"]
# lots reconstitués : même étiquette et Agtron voisin entre lignes consécutives (approximation)
lots = ((d.Label != d.Label.shift()) | (ag.diff().abs() > 4)).cumsum().values


def essai(nom, num, tr, te, m):
    a, b, (ens, _, _) = preparer(X, y, tr, te); reg = regler(X, y, tr, Q, [m]); L = []
    for q in Q:
        s, p = ens[q], reg[q, m][1]; pr = creer(m, p).fit(a[:, s], y[tr]).predict(b[:, s])
        L.append({"protocole": nom, "essai": num, "modele": m, "selection": q, "nb_canaux": len(s), **mesures(y[te], pr), "exact_3classes": np.mean(np.minimum(pr, 2) == np.minimum(y[te], 2)), "ecart_max": np.abs(pr - y[te]).max()})
    if m == "KNN":
        i = [canaux.index("860 nm")]; pr = LR(C=100, max_iter=5000).fit(a[:, i], y[tr]).predict(b[:, i])
        L.append({"protocole": nom, "essai": num, "modele": "Témoin 860 nm", "selection": "1 canal", "nb_canaux": 1, **mesures(y[te], pr), "ecart_max": np.abs(pr - y[te]).max()})
    return L


I = np.arange(len(y)); J = [("stratifie", g, *train_test_split(I, test_size=0.25, stratify=y, random_state=g)) for g in range(20)]
J += [("lots", k, i, j) for k, (i, j) in enumerate(StratifiedGroupKFold(4, shuffle=True, random_state=GRAINE).split(X, y, lots))]
J += [("origine exclue", o, I[d.Label != o], I[d.Label == o]) for o in sorted(d.Label.unique())]
R = Parallel(24)(delayed(essai)(n, k, i, j, m) for m in reversed(MODELES) for n, k, i, j in J)
T = pd.DataFrame([z for r in R for z in r]); T.to_csv(RES / "repetitions.csv", index=False)
print("lots", lots.max())
G = T.groupby(["protocole", "selection", "modele"]).agg(moy=("exactitude", "mean"), et=("exactitude", "std"), mini=("exactitude", "min"), f1=("f1_macro", "mean"), k=("nb_canaux", "mean"), c3=("exact_3classes", "mean"), saut=("ecart_max", "max"))
print(G.round(3).to_string()); print(T[T.protocole == "origine exclue"].pivot_table(index=["selection", "modele"], columns="essai", values="exactitude").round(3).to_string())
