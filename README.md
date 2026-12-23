# Degré de torréfaction du café avec le capteur AS7265X

Code et résultats du mémoire de Master 2 Big Data Analytics (UVCI) de YAPI Sadjro Jean Michael.

**Par où commencer ?** Ouvrir `notebook_explique.ipynb` : chaque étape y est expliquée avec des mots simples.

## Contenu

| Fichier | Rôle |
|---|---|
| `notebook_explique.ipynb` | Présentation pas à pas, avec les résultats |
| `notebook_explique.html` | Le même notebook, à lire dans un navigateur |
| `commun.py` | Fonctions partagées : données, classes, sélection, réglage, mesures |
| `1_partage_principal.py` | Tableaux 1 à 5 (partage stratifié 75/25, graine 42) |
| `2_repetitions.py` | Tableaux 6 et 7 (20 partages avec les graines 0 à 19, lots séparés, origine absente) |
| `3_figures.py` | Figures 3 à 11 |
| `4_limites.py` | Tableau 8 : tests des limites (SMOTE, empilement, taille, classes, lots, lumière, Agtron) |
| `donnees/` | Jeu de données de Sagita (2025), licence CC BY 4.0 |
| `resultats/` | Résultats bruts et liste des échantillons (`manifeste_partage.csv`) |
| `figures/` | Figures du mémoire |

Les figures 1 et 2 sont des schémas. Elles ne sont pas produites par le code.

## Refaire les calculs

```
pip install -r requirements.txt
python 1_partage_principal.py
python 2_repetitions.py
python 3_figures.py
python 4_limites.py
```

`2_repetitions.py` et `4_limites.py` sont longs (plus de dix minutes chacun sur un ordinateur puissant).

## Classes

Clair : Agtron de 70 et plus. Moyen : de 50 à moins de 70. Foncé : de 30 à moins de 50. Très foncé : moins de 30.
Les sigles AF, AG, RD et RT désignent l'origine du café, pas sa torréfaction.

## Source des données

Sagita, D. (2025). *Reflectance intensity dataset of roast coffee beans measured with AS7265X sensor* (Version 1) [Jeu de données]. Mendeley Data. https://doi.org/10.17632/zpv2kjcyh7.1
