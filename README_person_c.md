# Personne C — reproduction INSECTS et extension

## Données pour le chargeur du groupe

Les archives NumPy dans `data/` contiennent `X`, une matrice d'observations, et `y`, un vecteur contenant `0` pour les observations normales et `1` pour les anomalies.

| Nom passé à `load_dataset()` | Archive | Forme de `X` | Forme de `y` | Anomalies |
|---|---|---:|---:|---:|
| `satellite` | `satellite.npz` | (6 435, 36) | (6 435,) | 2 036 |
| `insects` | `insects.npz` | (212 514, 33) | (212 514,) | 11 701 |
| `insects_10` | `insects_10.npz` | (212 514, 10) | (212 514,) | 11 701 |
| `synthetic_drift` | `synthetic_drift.npz` | (30 000, 2) | (30 000,) | 1 651 |
| `annthyroid` | `annthyroid.npz` | (7 200, 6) | (7 200,) | 534 |
| `nyc_taxi_shingle` | `nyc_taxi_shingle.npz` | (10 273, 48) | (10 273,) | 536 |
| `mammography` | `mammography.npz` | (11 183, 6) | (11 183,) | 260 |
| `shuttle` | `shuttle.npz` | (49 097, 9) | (49 097,) | 3 511 |
| `smtp` | `smtp.npz` | (95 156, 3) | (95 156,) | 30 |

`satellite_X.npy` et `satellite_y.npy` sont aussi fournis individuellement. La commande de B lit les deux tableaux dans `data/satellite.npz`. Pour les deux versions d'INSECTS et le flux synthétique, le programme conserve l'ordre temporel. Les positions des changements sont dans `data/drift_points.csv`.

Utiliser Python 3.10 avec les versions de `requirements.txt` pour le programme du groupe.

```bash
python -m pip install -r requirements.txt
python -m src.prepare_data
python -m src.run --method oifor --dataset satellite --seeds 0 1 2
```

`python -m src.prepare_data --all` récupère aussi les dix autres jeux stationnaires. `--source-dir` réutilise les CSV d'origine disponibles localement. Le script a été vérifié sur les fichiers publiés par les auteurs. Le CSV d'Annthyroid contient 7 200 lignes et celui de HTTP 567 498, tandis que le tableau du papier en annonce respectivement 6 832 et 567 497. Le script conserve les observations des fichiers publiés. [Dépôt source](https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/e528c86b77219791d026d732f618efb0c7bde3c1/datasets)

## Résultats à intégrer au rapport

- `results/person_c/insects_runs.csv` contient les 30 exécutions déjà faites sur INSECTS, au format CSV du groupe. Pour `figures/person_c_figure7.pdf` et `results/person_c/insects_reference_comparison.csv`, on prend la médiane des scores par observation avant le calcul des AUC locales, comme dans le code des auteurs. Les courbes reproduites ont 3 répétitions chacune. La référence en a 30 pour oIFOR et 25 pour chaque baseline.
- `results/person_c/extension_summary.csv` présente la médiane des AUC et des temps pour chaque réglage de la forêt. Les CSV d'AUC locale et de récupération documentent les changements dans le flux. La figure est `figures/person_c_extension_drift.png`.
- `report/person_c.md` contient la section scientifique en anglais, la conclusion et les références. `slides/person_c_extension.pptx` contient les diapositives du groupe de travail sur l'extension. Le brouillon de l'e-mail est dans `report/submission_email.md`.

`reproduction_insects/person_c_insects.zip` conserve la reproduction INSECTS autonome, avec ses scores individuels, le protocole et les courbes des auteurs. Cette reproduction utilise les seeds 42, 43 et 44 et le découpage en lots du code publié. L'extension utilise les seeds 0, 1 et 2 et les lots de 100 du programme du groupe.

## Relancer l'extension

```bash
python -m src.person_c_extension --workers 4
python -m src.plot_person_c_extension
python -m pytest -q
```

La première commande compare le réglage par défaut, les réglages court et long, puis la forêt qui mélange leurs arbres. Toutes les variantes utilisent 32 arbres. Elle peut reprendre à partir des résultats par seed dans `data/extension_runs/`. Après un changement dans les données ou le code du modèle, utiliser `--rerun` pour recalculer les résultats.

Le patch `person_c_changes.patch` reprend la contribution C vérifiée sur le commit `c0a5dda`. Les archives de données restent dans le dossier local `data/`, que le dépôt ignore. La section de Personne C s'intègre aux parties méthode et résultats des autres membres. Le brouillon d'e-mail est destiné à la remise du dossier de groupe, une fois le rapport assemblé.
