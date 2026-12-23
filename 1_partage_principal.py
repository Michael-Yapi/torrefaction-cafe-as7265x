"""Tableaux principaux : un seul partage stratifié 75/25 (graine 42), utilisé partout."""
import json, pickle, sys
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from commun import *

d, canaux, y = charger(); X = d[canaux].values
tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=GRAINE)
man = pd.DataFrame({"No": d["No"], "origine": d["Label"], "agtron": d["Agtron value"], "classe": [CLASSES[i] for i in y], "partage": "entrainement"})
man.loc[te, "partage"] = "test"; man.to_csv(RES / "manifeste_partage.csv", index=False)
a, b, (ens, sco, votes) = preparer(X, y, tr, te)
quels = SELECTEURS + ["Vote 1/5", "Vote 2/5", "Vote 3/5", "18 canaux"]
r = Parallel(-1)(delayed(regler)(X, y, tr, [q], [m]) for m in reversed(MODELES) for q in quels)
reg = {k: v for z in r for k, v in z.items()}
L, sortie = [], {}
for (q, m), (cv, p) in reg.items():
    s = ens[q]; c = creer(m, p).fit(a[:, s], y[tr]); pr = c.predict(b[:, s]); pb = probas(c, m, p, a[:, s], y[tr], b[:, s])
    L.append({"selection": q, "nb_canaux": len(s), "modele": m, "exactitude_cv": cv, **mesures(y[te], pr, pb), "hyperparametres": json.dumps(p)}); sortie[q, m] = (pr, pb)
T = pd.DataFrame(L); T.to_csv(RES / "partage_principal.csv", index=False)
pd.DataFrame({"canal": canaux, **sco, "votes": votes}).to_csv(RES / "selection_canaux.csv", index=False)
# meilleur score en validation croisée ; le mémoire retient ensuite le Random Forest pour sa régularité (2_repetitions.py)
V = T[T.selection == "Vote 2/5"].sort_values("exactitude_cv", ascending=False); champ = V.iloc[0].modele
F = []
for m in MODELES:
    p = reg["Vote 2/5", m][1]; s = ens["Vote 2/5"]; pr, _ = sortie["Vote 2/5", m]
    F.append({"modele": m, "strategie": "4 classes", **mesures(y[te], pr, sortie["Vote 2/5", m][1])})
    po = PolynomialFeatures(2, interaction_only=True, include_bias=False); A, B = po.fit_transform(a[:, s]), po.transform(b[:, s])
    c = creer(m, p).fit(A, y[tr]); F.append({"modele": m, "strategie": "4 classes + interactions", **mesures(y[te], c.predict(B), probas(c, m, p, A, y[tr], B)), "nb_var": A.shape[1]})
    y3 = np.minimum(y, 2); F.append({"modele": m, "strategie": "fusion apres prediction", **mesures(y3[te], np.minimum(pr, 2))})
    c = creer(m, p).fit(a[:, s], y3[tr]); F.append({"modele": m, "strategie": "3 classes reentraine", **mesures(y3[te], c.predict(b[:, s]), probas(c, m, p, a[:, s], y3[tr], b[:, s]))})
pd.DataFrame(F).to_csv(RES / "strategies.csv", index=False)
pickle.dump({"y": y[te], "te": te, "sortie": sortie, "champion": champ}, open(RES / "predictions.pkl", "wb"))
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 80)
print(pd.crosstab(d.Label, y), np.bincount(y), np.bincount(y[tr]), np.bincount(y[te])); print({q: [canaux[i] for i in v] for q, v in ens.items()})
print(T.round(3).to_string()); print("champion", champ); print(pd.DataFrame(F).round(3).to_string())
for m in MODELES: print(m, confusion_matrix(y[te], sortie["Vote 2/5", m][0]).tolist())
