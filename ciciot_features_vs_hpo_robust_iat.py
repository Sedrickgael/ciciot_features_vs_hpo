#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Same Traffic, Different Truths — robust script version (Q1 level)
====================================================================
Effects of features and hyperparameters on three versions of the same IoT captures:
CICIoT2023 (46 features, A1), CICIoT2023 per-capture CSV (39 features, A2), CIC IoT-DIAD 2024 (B).

This script contains the whole notebook `ciciot_features_vs_hpo.ipynb` (sections 0 to 15,
existing results reused: runs.csv, Optuna studies, selections) and adds a section 16
of robustness analyses answering the objections a Q1 reviewer will raise:

  R1  Capture-level split (A2, B) versus random row split: score inflation
      caused by neighbouring rows of the same capture; feasibility family by family.
  R2  Controlled composition: same attacks, same counts per attack in every version,
      sample redrawn at every seed; decomposition of the gap between versions
      (A1 -> A1 without IAT/Number/Weight -> A2 -> B local flows -> B).
  R3  Statistics without pseudo-replication: mixed model (block = version x seed, which share
      the same split), bootstrap CIs of variance shares (resampling seeds),
      η² on the logit and rank scales, equivalence (TOST) of tuning, Nemenyi diagrams.
  R4  Tuning scale: hyperparameters chosen on 20,000 rows then applied to ~250,000;
      comparison with tuning on the full training set (optional, costly: --robust ...,hpo).
  R5  Sensitivity to k (selection size): cost of selection as a function of k and of the
      fraction of features kept (k = 15 is not the same fraction everywhere).
  R6  Nearest-neighbour leakage audit: test -> train distance and 1-NN score,
      random split versus capture split.
  R7  Learning curves: is the gap between versions only a sample-size effect?
  R8  Additional figures: recall per family, validation versus test, cost-performance,
      variability across seeds.
  R9  Reduced factorial at default hyperparameters without IAT/Number/Weight: do the variance shares
      of version, model and features hold once the suspected columns are removed?

This file, ciciot_features_vs_hpo_robust_iat.py (19 December 2026), is a copy of ciciot_features_vs_hpo_robust.py
with three additions on the IAT column. Nothing else is changed, and the caches of the original script are reused.
  4.4    IAT of the 46-feature version read as a capture date, row by row over all the files read, and compared
         with the capture timestamps of CIC IoT-DIAD 2024 (tables T2d to T2g, figure C8). Always executed.
  13.1b  Transfer between versions without the aligned notion built on IAT (tables T12b and T12c, figure 4b).
         Always executed, cached like 13.1.
  R9     See above (tables R9, R9b, R9c, R9d, figure R9). Module name: iat (included in 'all' and in the default).

Usage
-----
    python ciciot_features_vs_hpo_robust_iat.py --robust all,hpo                     # reuses every cached result, computes only the additions
    python ciciot_features_vs_hpo_robuste.py --demo                                  # whole pipeline on synthetic data                      # chaîne complète sur données synthétiques
    python ciciot_features_vs_hpo_robuste.py --project-dir /path/project   # real data (data/raw/...)
    python ciciot_features_vs_hpo_robuste.py --analyse-only                          # reuse runs.csv, no new training in 8.1               # réutilise runs.csv sans nouvel entraînement
    python ciciot_features_vs_hpo_robuste.py --robust split,composition             # only some modules   # seulement certains modules
    python ciciot_features_vs_hpo_robuste.py --robust all,hpo                       # everything, including R4 (long)

Cache: every finished unit of work is written to outputs/cache/units/ immediately; a new execution
skips finished units (resume after interruption). Changing data or settings opens a new cache file.
Use --recompute all (or a list of caches) to force recomputation.             # tout, y compris R4 (long)
"""
import argparse, os, sys

_parser = argparse.ArgumentParser(description="Same Traffic, Different Truths — robust pipeline")
_parser.add_argument("--demo", action="store_true", help="synthetic data (pipeline test)")
_parser.add_argument("--project-dir", default=".", help="project root (contains data/raw)")
_parser.add_argument("--analyse-only", action="store_true", help="no training in loop 8.1 (reuse runs.csv)")
_parser.add_argument("--run-versions", default=None, help="e.g. A1,A2 (default: all)")
_parser.add_argument("--run-models", default=None, help="e.g. rf,lgbm (default: all)")
_parser.add_argument("--split-mode", choices=["random", "group"], default=None,
                     help="split of the main loop (notebook default: random)")
_parser.add_argument("--robust", default="split,composition,stats,k,leakage,learning,figures,iat",
                     help="section 16 modules: split, composition, stats, k, leakage, learning, figures, iat, hpo; "
                          "'all' = all except hpo; 'none' = none")
_parser.add_argument("--recompute", default="", help="caches to ignore: all, or a list among transfer, ablation, capture_labels, "
                     "R1_split, R2_composition, R3, R4_hpo_scale, R5_k_sensitivity, R6_nearest_neighbour, R7_learning_curves, "
                     "transfer_no_suspects, R9_no_suspects")
ARGS = _parser.parse_args()
os.chdir(ARGS.project_dir)

import matplotlib
matplotlib.use("Agg")                                                # pas de fenêtre : figures enregistrées sur disque

import pandas as _pd
_pd.set_option("display.width", 220)
_pd.set_option("display.max_columns", 40)
_pd.set_option("display.max_rows", 200)


def show(obj):
    """Replaces Jupyter's automatic display."""
    if obj is None:
        return
    if hasattr(obj, "to_string"):
        try:
            print(obj.to_string()); return
        except Exception:
            pass
    print(obj)


display = show
Markdown = str

# # Same Traffic, Different Truths
# ## Effets des features et des hyperparamètres sur trois versions des mêmes captures IoT : CICIoT2023 (CSV et Merged) et CIC IoT-DIAD 2024
#
# Notebook expérimental complet, de la création de l'environnement à la conclusion.
#
# | Partie | Contenu | Question de recherche |
# |---|---|---|
# | 0 | Environnement conda, versions | — |
# | 1 | Configuration du projet | — |
# | 2 | Chargement des trois versions (échantillonnage en deux passes) | — |
# | 3 | Harmonisation des étiquettes (8 classes / binaire) et périmètre commun par capture | — |
# | 4 | Audit qualité : doublons, conflits, inf/NaN, variance nulle ; nature des colonnes IAT, Number et Weight (4.3) | — |
# | 5 | Nettoyage harmonisé et features alignées entre versions | — |
# | 6 | Étude comparative : classes, lien features-cible, features propres à chaque version, Bartlett/KMO/VIF et décision ACP | QR1, QR3 |
# | 7 | Protocole : découpage train/validation/test, Pipeline, régimes F et H, modèles | — |
# | 8 | Boucle expérimentale factorielle (reprenable) | QR1–QR3 |
# | 9 | QR1 : effet de version ; matrices de confusion par famille | QR1 |
# | 10 | QR2 : effets bruts, ANOVA, η² partiel, tests | QR2 |
# | 11 | Importance des hyperparamètres (fANOVA) | QR2 |
# | 12 | QR3 : stabilité des features sélectionnées | QR3 |
# | 13 | QR4 : transfert croisé entre versions (deux mises à l'échelle) ; ablation des features soupçonnées de fuite ; étiquettes par capture (13.3) | QR4 |
# | 14 | Figures et tableaux pour l'article | — |
# | 15 | Conclusion (générée à partir des résultats) | — |
#
# **Les trois versions.**
#
# | Code | Version | Extracteur | Fichiers | Ce que la comparaison isole |
# |---|---|---|---|---|
# | A1 | CICIoT2023, publication à 46 features | fenêtres de paquets | `part-*.csv`, captures mélangées, colonne `label` | la version la plus citée (référence) |
# | A2 | CICIoT2023, CSV par capture | fenêtres de paquets, 39 features | un CSV par capture PCAP | A1 → A2 : autre calcul des features sur les mêmes fenêtres de paquets (jeu de colonnes, IAT, Number) |
# | B | CIC IoT-DIAD 2024 | CICFlowMeter, flux bidirectionnels | un CSV par capture PCAP, étiquette dans le nom | A2 → B : extracteur et unité d'observation (flux au lieu de fenêtres de paquets), mêmes captures |
#
# MERGED_CSV n'est pas traité comme une version : il a les mêmes colonnes que les CSV par capture et 96 % de leurs lignes, mélangées (vérification en 4.2).
#
# **Mode démo.** Avec `DEMO = True`, le notebook génère de petites données synthétiques au format des trois versions et tourne en quelques minutes. Cela sert à valider la chaîne. Passez `DEMO = False` et renseignez les chemins pour les vraies données.

# ## Journal des corrections — 27 novembre 2026
#
# Le notebook d'origine est conservé dans `ciciot_features_vs_hpo.avant_corrections_2026-11-27.ipynb`. Les résultats de la boucle (`runs.csv`, études Optuna, sélections) ne sont pas modifiés. Les cellules de code modifiées ou ajoutées n'ont plus de sortie : relancez tout le notebook. Les 900 exécutions de la boucle 8.1 sont reconnues et sautées ; le reste devrait prendre de l'ordre d'une heure (estimation d'après les durées de la première exécution, non mesurée).
#
# **Données vérifiées sur les fichiers complets** (rapport, tableaux et scripts dans `verification_donnees/`)
#
# | Version | Constat |
# |---|---|
# | A1 | 20 fichiers `part-*` présents. 8 sont lus ; les 12 autres font 0 octet et leur contenu, complet et sain, est resté dans des `.csv.part` (téléchargements non finalisés par le navigateur). Les 20 fichiers font 4,72 M lignes, soit environ 10 % des lignes de la publication (estimé d'après A2, qui décrit les mêmes fenêtres). |
# | A2 | 309 fichiers identiques à `CSV.zip`, 46,78 M lignes, même en-tête partout. 3 fichiers sont tronqués dans l'archive elle-même (DoS-UDP_Flood7, 8 et 9), hors du périmètre commun. |
# | Merged | 63 fichiers identiques à `MERGED_CSV.zip`, 45,02 M lignes ; 9 fichiers tronqués dans l'archive. Sert seulement à la vérification 4.2. |
# | B | 48 captures valides (9,11 M flux), sans fichier abîmé ; 5 fichiers DoS-TCP_Flood d'une seule ligne et un sous-dossier vide. Pour 42 captures sur 48, le total de paquets est celui de la capture de même nom dans A2 à 3 % près : ce sont bien les mêmes captures. |
#
# **Ce qui a changé dans le notebook**
#
# | Où | Changement |
# |---|---|
# | 1.4 | Les téléchargements incomplets (fichiers de 0 octet, `.part`) sont signalés et listés dans `T0c`. |
# | 2.1, 3.1, 7.1, 8.1, 11.1 | Empreinte des données par version (`results/data_fingerprints.json`). Si les fichiers ou le tirage d'une version changent, ses exécutions sont recalculées sous un nouveau protocole, sans être mélangées aux anciennes. Aucun effet tant que les données ne changent pas. |
# | 4.3 (nouvelle) | Nature des colonnes IAT, Number et Weight, attaque par attaque. |
# | 5.1 | Chaque ligne nettoyée garde sa position dans l'échantillon brut (pour 13.3). |
# | 9.1 | Meilleure configuration choisie sur la validation ; intervalle de l'écart entre versions, delta de Cliff, plancher du test de Mann-Whitney. |
# | 10.2b (nouvelle) | Parts de la variance totale (η² classique), ANOVA avec les interactions du modèle. |
# | 12.1 | Une ligne par version et régime (les résultats étaient répétés une fois par modèle). |
# | 13.1 | Un seul entraînement par version source ; deux mises à l'échelle de la cible ; plancher d'une prédiction constante ; repérage des prédictions dégénérées. |
# | 13.2 | Médiane et étendue des écarts, en plus de la moyenne. |
# | 13.3 (nouvelle) | Part du trafic de fond dans les captures d'attaque de B et sensibilité des scores à l'étiquetage par capture. |
# | 14.1 | Figure 1 (parts de variance), figure 3 (coût de la sélection contre gain du réglage), figure 4 (deux matrices de transfert). |
# | 15.1 | Synthèse et menaces à la validité réécrites en conséquence. |

# ## 0. Environnement conda
#
# À exécuter **une seule fois** dans un terminal, à la racine du projet (le fichier `environment.yml` est fourni à côté du notebook) :
#
# ```bash
# conda env create -f environment.yml
# conda activate ciciot-fh
# python -m ipykernel install --user --name ciciot-fh --display-name "Python (ciciot-fh)"
# jupyter lab
# ```
#
# Puis choisir le noyau **Python (ciciot-fh)** dans Jupyter.
#
# Arborescence attendue :
#
# ```
# projet/
# ├── environment.yml
# ├── ciciot_features_vs_hpo.ipynb
# ├── data/
# │   └── raw/
# │       ├── CICIoT2023/
# │       │   ├── V2023/part-*.csv           # A1 : publication à 46 features
# │       │   ├── CSV/<attaque>/*.pcap.csv   # A2 : un fichier par capture, 39 features
# │       │   └── Merged01.csv … Merged63.csv  # MERGED_CSV : seulement pour la vérification 4.2
# │       └── CIC-IoT-DIAD-2024/            # B : *.pcap_Flow.csv (sous-dossiers acceptés)
# └── outputs/                            # créé automatiquement (cache, résultats, figures, tableaux)
# ```

# **Étape 0.1 — Vérifier l'environnement.**
# *Ce que fait la cellule :* importe chaque bibliothèque et affiche sa version.
# *Pourquoi :* un relecteur doit pouvoir reproduire les chiffres ; les versions sont aussi écrites dans `config.json`.
# *Si elle échoue :* le noyau n'est pas `ciciot-fh`, ou l'environnement n'a pas été créé.

# ============================================================================
# Cellule 4
# ============================================================================
# 0.1 Vérification de l'environnement, diagnostic et traçabilité des versions
import sys, platform, json, importlib, importlib.metadata as md_   # outils système, JSON, import dynamique, métadonnées des paquets
from pathlib import Path                                            # manipulation des chemins de fichiers

CRITIQUES = ["numpy", "pandas", "scipy", "sklearn", "imblearn", "lightgbm", "optuna", "statsmodels"]   # sans eux, aucun résultat possible
OPTIONNELS = {"matplotlib": "figures", "pyarrow": "parquet cache (pickle otherwise)", "joblib": "parallelism"}   # utiles mais non bloquants
DIST = {"sklearn": "scikit-learn", "imblearn": "imbalanced-learn"}   # nom d'import -> nom du paquet installé (quand ils diffèrent)

versions = {"python": sys.version.split()[0], "platform": platform.platform()}   # versions enregistrées pour la reproductibilité
problemes, absents_critiques = {}, []                                            # paquets absents ou cassés ; critiques manquants

def installations(dist_name):                                        # liste toutes les copies installées d'un paquet
    # Plusieurs copies visibles = mélange pip/conda, cause classique d'erreurs au chargement
    return sorted({(d.version, str(d.locate_file(""))) for d in md_.distributions()   # (version, emplacement) de chaque copie
                   if (d.metadata["Name"] or "").lower() == dist_name.lower()})      # filtrées sur le nom du paquet

for p in CRITIQUES + list(OPTIONNELS):                               # on teste chaque paquet un par un
    try:                                                             # tentative d'import
        mod = importlib.import_module(p)                             # import du paquet
        versions[p] = f"{mod.__version__}   ({Path(mod.__file__).parent})"   # version + dossier d'installation
    except ImportError:                                              # paquet introuvable
        problemes[p] = "absent"                                      # noté comme absent
        if p in CRITIQUES:                                           # s'il est critique...
            absents_critiques.append(p)                              # ...il bloquera le notebook plus bas
    except Exception as e:                                           # paquet présent mais qui plante au chargement
        problemes[p] = f"broken ({type(e).__name__}: {e})"            # message d'erreur conservé pour le diagnostic
        if p in CRITIQUES:                                           # s'il est critique...
            absents_critiques.append(p)                              # ...il bloquera aussi

# Un import de matplotlib peut réussir alors que pyplot échoue : on teste pyplot à part
HAS_MPL = False                                                      # par défaut : pas de figures
if "matplotlib" not in problemes:                                    # seulement si matplotlib s'est importé
    try:                                                             # tentative d'import de pyplot
        import matplotlib.pyplot as plt                              # module de tracé
        HAS_MPL = True                                               # figures disponibles
    except Exception as e:                                           # pyplot cassé
        problemes["matplotlib"] = f"broken ({type(e).__name__}: {e})"  # signalé dans le diagnostic
HAS_PARQUET = "pyarrow" not in problemes                             # cache parquet si pyarrow fonctionne, sinon pickle

print("Python used:", sys.executable)                            # vérifie qu'on est bien dans l'environnement ciciot-fh
for k, v in versions.items():                                        # pour chaque paquet testé...
    print(f"  {k:12s} {v}")                                          # ...affiche sa version et son emplacement

env_dir = Path(sys.executable).parent.parent                         # dossier racine de l'environnement conda
locaux = [f.name for f in Path.cwd().iterdir() if f.stem.lower() in {p.lower() for p in CRITIQUES + list(OPTIONNELS)} | {"pyplot"}]   # fichiers du projet qui masqueraient une bibliothèque
if locaux:                                                           # s'il y en a...
    print(f"\nWARNING: the project folder contains {locaux}. Python loads them instead of the real libraries: rename them.")   # ...on prévient

if problemes:                                                        # au moins un paquet absent ou cassé
    print("\nDiagnostic :")                                          # en-tête du diagnostic
    for p, status in problemes.items():                                # pour chaque paquet en échec
        dist = DIST.get(p, p)                                        # nom du paquet à réinstaller
        copies = installations(dist)                                 # copies installées
        role = "CRITICAL" if p in CRITIQUES else f"optional, used for: {OPTIONNELS[p]}"   # gravité
        print(f"- {p} [{role}]: {status}")                            # état du paquet
        if len(copies) > 1:                                          # plusieurs copies -> mélange pip/conda
            print(f"    {len(copies)} copies installed at the same time: {[v for v, _ in copies]} -> pip/conda mix.")   # explication
        print("    Fix (terminal, environment activated, then restart the kernel):")   # mode d'emploi
        if copies:                                                   # une copie pip existe peut-être
            print(f"      {env_dir}/bin/python -m pip uninstall -y {dist}")   # commande pour retirer la copie pip
        print(f"      conda install -p {env_dir} -c conda-forge --force-reinstall {dist}")   # commande pour réinstaller proprement

if absents_critiques:                                                # paquet critique indisponible
    raise RuntimeError(f"Critical packages unavailable: {absents_critiques}. Apply the fixes above, "   # arrêt explicite
                       "restart and run again.")   # avec la marche à suivre
if problemes:                                                        # seulement des paquets optionnels en échec
    print("\nThe script continues: " + ("figures disabled. " if not HAS_MPL else "")   # ce qui est désactivé
          + ("pickle cache instead of parquet. " if not HAS_PARQUET else "")          # repli du cache
          + "Results and tables are not affected.")                       # rassure sur les résultats
else:                                                                # tout est en ordre
    print("\nEnvironment complete.")                                # confirmation

# ## 1. Configuration
#
# Tous les paramètres de l'étude sont ici. Le plan factoriel complet est : **version × régime de features (F) × régime d'hyperparamètres (H) × modèle (M) × graine (S)**.
#
# Ordre de grandeur en mode réel avec les valeurs par défaut : 3 versions × 5 régimes F × 3 régimes H × 4 modèles × 5 graines = 900 entraînements finaux, plus les essais d'optimisation (9,1 jours de calcul lors de l'exécution du 25 octobre au 4 novembre 2026, dont environ 57 % pour le MLP et 41 % pour LightGBM). Lancez la boucle par morceaux (une version ou un modèle à la fois) : elle reprend là où elle s'est arrêtée.

# **Étape 1.1 — Fixer tous les paramètres de l'étude.**
# *Ce que fait la cellule :* déclare les trois versions comparées (A1 = CICIoT2023 à 46 features, A2 = CICIoT2023 en CSV par capture, 39 features, B = CIC IoT-DIAD 2024) avec leur dossier et le motif de leurs fichiers, puis la tâche, la taille d'échantillon, les graines, le découpage 3 voies, le périmètre commun, la gestion du déséquilibre, les régimes F et H, les modèles et le budget de réglage.
# *Pourquoi trois versions :* A1 → A2 change le calcul des features (jeu de colonnes, IAT, Number, doublons) sur les mêmes fenêtres de paquets ; A2 → B change l'extracteur et l'unité d'observation (flux) sur les mêmes captures. Les deux écarts sont ainsi séparés.
# *Budget :* 5 graines, 50 essais par réglage sur un sous-échantillon de 20 000 lignes ; la sélection F1-F3 est calculée une seule fois par graine (7.1).
# *Pourquoi :* tout ce qui change un résultat est ici et nulle part ailleurs, puis sauvegardé dans `config.json`.
# *À modifier :* `DEMO`, les chemins de `VERSIONS`, et éventuellement `COMMON_SCOPE`, `IMBALANCE` et `SPLIT_MODE`.

# ============================================================================
# Cellule 7
# ============================================================================
# 1.1 Paramètres de l'étude
import os, time, warnings                                            # système, mesure du temps, gestion des avertissements
import numpy as np                                                   # calcul numérique
import pandas as pd                                                  # tableaux de données

warnings.filterwarnings("ignore", category=UserWarning)              # masque les avertissements bavards des bibliothèques
warnings.filterwarnings("ignore", category=FutureWarning)            # idem pour les annonces de changements futurs

DEMO = ARGS.demo                                                      # True = données synthétiques de test ; False = vraies données

# Les trois versions du même trafic. Pour chacune : dossier, motif des fichiers, lecture récursive ou non.
#   A1 · CICIoT2023, publication à 46 features (fichiers part-*.csv, captures mélangées, colonne "label")
#   A2 · CICIoT2023, CSV par capture PCAP (39 features ; MERGED_CSV n'en est que la concaténation, donc non repris)
#   B  · CIC IoT-DIAD 2024, flux CICFlowMeter, un CSV par capture PCAP (étiquette = nom du fichier)
VERSIONS = {                                                         # nom court -> description
    "A1": dict(title="CICIoT2023 (46 features)", path=Path("data/raw/CICIoT2023/V2023"), pattern="*.csv", recursive=False),
    "A2": dict(title="CICIoT2023 per-capture CSV", path=Path("data/raw/CICIoT2023/CSV"), pattern="*.csv", recursive=True),
    "B":  dict(title="CIC IoT-DIAD 2024", path=Path("data/raw/CIC-IoT-DIAD-2024"), pattern="*.csv", recursive=True),
}
V = list(VERSIONS)                                                   # ordre des versions dans tous les tableaux
PAIRS = [(a, b) for i, a in enumerate(V) for b in V[i + 1:]]         # paires : A1-A2 (publication), A2-B (extracteur, mêmes captures), A1-B
OUT = Path("outputs_demo" if DEMO else "outputs")                    # dossier des sorties, séparé entre démo et réel
for sub in ["cache", "results", "tables", "figures"]:                # sous-dossiers de sortie
    (OUT / sub).mkdir(parents=True, exist_ok=True)                   # créés s'ils n'existent pas

TASK = "multiclass8"                                                 # tâche : "multiclass8" (bénin + 7 familles) ou "binary"
N_PER_VERSION = 3_000 if DEMO else 300_000                           # taille de l'échantillon de travail par version (total, pas par classe)
FLOOR = 100 if DEMO else 2_000                                       # nombre minimal de lignes par famille (classes rares)
SEEDS = [0, 1, 2] if DEMO else list(range(5))                        # graines : chaque graine = un découpage et une exécution
VAL_SIZE = 0.15                                                      # part de validation : sert à choisir les hyperparamètres
TEST_SIZE = 0.15                                                     # part de test : évaluée une seule fois par exécution
REFIT_ON_TRAIN_VAL = True                                            # modèle final ré-entraîné sur train + validation avant le test
SPLIT_MODE = ARGS.split_mode or "random"                             # "random" (stratifié) ou "group" (par fichier de capture)
DROP_DST_PORT = True                                                 # retire le port destination (B), qui peut révéler l'attaque
# Périmètre commun (comparaison équitable) :
#   "capture" : versions découpées par capture (A2, B) limitées aux captures PCAP présentes dans toutes ces versions,
#               puis toutes les versions limitées aux attaques communes (A1 mélange les captures : filtre par attaque seulement)
#   "fine"    : attaques (étiquettes fines) présentes dans toutes les versions
#   "family"  : familles présentes dans toutes les versions
#   "none"    : tout est gardé (les écarts de couverture biaisent alors la comparaison)
COMMON_SCOPE = "capture"                                             # périmètre retenu
SUSPECT_FEATURES = ["IAT", "Number", "Weight"]                       # features soupçonnées de fuite (ablation 13.2)

K_FEATURES = 15                                                      # taille fixe des sous-ensembles F1 à F3 (comparaison à taille égale)
F_REGIMES = ["F0_all", "F1_mi", "F2_embedded", "F3_rfe", "F4_aligned"]   # régimes de features ; "F5_pca" ajouté en 6.5 si justifié
PCA_REGIME = "auto"                                                  # "auto" (règle de décision 6.5), "oui" ou "non"
# Déséquilibre des classes : traité UNIQUEMENT sur les données d'ajustement (train, puis train + validation)
#   "class_weight" : poids inverses aux fréquences (RF, LightGBM, LogReg) ; sur-échantillonnage aléatoire pour le MLP
#   "ros" / "rus" / "smote" : sur-échantillonnage aléatoire / sous-échantillonnage / SMOTE, pour tous les modèles
#   "none" : aucun traitement (contrôle)
IMBALANCE = "class_weight"                                           # stratégie retenue
H_REGIMES = ["H0_default", "H1_random", "H2_tpe"]                    # hyperparamètres : défauts, recherche aléatoire, bayésien (TPE)
MODELS = ["rf", "lgbm", "logreg", "mlp"]                             # Random Forest, LightGBM, régression logistique, MLP

N_TRIALS = 4 if DEMO else 50                                         # budget d'essais, identique pour H1 et H2
HPO_MAX_ROWS = 1_500 if DEMO else 20_000                             # sous-échantillon du train utilisé pendant la recherche
SEL_MAX_ROWS = 2_000 if DEMO else 100_000                            # sous-échantillon du train pour la sélection F1-F3 (calculée une fois, 7.1)
N_JOBS = -1                                                          # -1 = tous les cœurs du processeur
N_EST_MAX = 150 if DEMO else 600                                     # nombre d'arbres maximal dans l'espace de recherche

GLOBAL_SEED = 42                                                     # graine globale (échantillonnage, sous-échantillons)
np.random.seed(GLOBAL_SEED)                                          # fixe le hasard de numpy

CONFIG = {k: v for k, v in dict(                                     # dictionnaire de tous les paramètres
    DEMO=DEMO, VERSIONS={k: {**d, "path": str(d["path"])} for k, d in VERSIONS.items()},   # versions (chemins en texte)
    TASK=TASK, N_PER_VERSION=N_PER_VERSION, FLOOR=FLOOR, SEEDS=SEEDS,                       # données
    VAL_SIZE=VAL_SIZE, TEST_SIZE=TEST_SIZE, REFIT_ON_TRAIN_VAL=REFIT_ON_TRAIN_VAL,           # découpage
    SPLIT_MODE=SPLIT_MODE, DROP_DST_PORT=DROP_DST_PORT, COMMON_SCOPE=COMMON_SCOPE,           # découpage, fuite, périmètre
    SUSPECT_FEATURES=SUSPECT_FEATURES, PCA_REGIME=PCA_REGIME, IMBALANCE=IMBALANCE,           # choix méthodologiques
    K_FEATURES=K_FEATURES, F_REGIMES=F_REGIMES, H_REGIMES=H_REGIMES, MODELS=MODELS,          # plan factoriel
    N_TRIALS=N_TRIALS, HPO_MAX_ROWS=HPO_MAX_ROWS).items()}                                   # budget de réglage
(OUT / "config.json").write_text(json.dumps({"config": CONFIG, "versions": versions}, indent=2))   # sauvegarde paramètres + versions
print(json.dumps(CONFIG, indent=2))                                  # affichage pour contrôle

# **Étape 1.2 — Déclarer les correspondances entre versions (seul choix manuel du schéma).**
# *Ce que fait la cellule :* pour chaque notion (taux de paquets, longueur moyenne, nombre de SYN...), liste les noms de colonnes possibles. Chaque version prend le premier nom qu'elle contient.
# *Pourquoi :* ces correspondances ne se déduisent pas des données. Les versions n'ont pas les mêmes lignes, donc aucune corrélation n'est calculable entre colonnes de versions différentes. C'est un choix d'expert, à reporter dans l'article.
# *Automatique :* les colonnes de même nom dans toutes les versions sont appariées seules (1.4) ; une notion absente d'une version est écartée.

# ============================================================================
# Cellule 9
# ============================================================================
# 1.2 Correspondances entre versions : le seul choix manuel du schéma
# Tout le reste (étiquette, identifiants, features) est déduit des fichiers en 1.4.
# Ces correspondances ne peuvent PAS être déduites des données : les versions n'ont pas les mêmes lignes
# (aucune corrélation calculable entre une colonne de A1 et une colonne de B), et les noms diffèrent.
# C'est un choix d'expert, à reporter tel quel dans l'article.
# Format : notion commune -> noms candidats. Pour chaque version, le premier nom présent est retenu ;
# une notion absente d'une version est écartée. Casse, espaces et _ / - sont ignorés.
# Une colonne qui porte le même nom dans toutes les versions est alignée automatiquement : inutile de l'écrire ici.
ALIGN_MANUAL = {                                                     # notion commune -> noms candidats (CICIoT2023, puis CICFlowMeter)
    "proto":        ["Protocol Type", "Protocol"],                   # protocole de transport
    "pkt_rate":     ["Rate", "Flow Packets/s"],                      # débit en paquets par seconde
    "hdr_len":      ["Header_Length", "Fwd Header Length"],          # longueur d'en-tête
    "len_min":      ["Min", "Packet Length Min"],                    # taille de paquet minimale
    "len_max":      ["Max", "Packet Length Max"],                    # taille de paquet maximale
    "len_mean":     ["AVG", "Packet Length Mean"],                   # taille de paquet moyenne
    "len_std":      ["Std", "Packet Length Std"],                    # écart-type de la taille des paquets
    "len_var":      ["Variance", "Packet Length Variance"],          # variance de la taille des paquets
    "avg_pkt_size": ["Tot size", "Average Packet Size"],             # taille moyenne des paquets
    "iat_mean":     ["IAT", "Flow IAT Mean"],                        # temps entre paquets
    "fin_cnt":      ["fin_count", "FIN Flag Count"],                 # nombre de drapeaux TCP FIN
    "syn_cnt":      ["syn_count", "SYN Flag Count"],                 # nombre de drapeaux TCP SYN
    "rst_cnt":      ["rst_count", "RST Flag Count"],                 # nombre de drapeaux TCP RST
    "ack_cnt":      ["ack_count", "ACK Flag Count"],                 # nombre de drapeaux TCP ACK
    "urg_cnt":      ["urg_count", "URG Flag Count"],                 # nombre de drapeaux TCP URG
    "duration":     ["flow_duration", "Flow Duration"],              # durée du flux
}
print(len(ALIGN_MANUAL), "common notions declared")               # contrôle

# **Étape 1.3 — Fichiers de démonstration (mode démo seulement).**
# *Ce que fait la cellule :* écrit de petits CSV synthétiques aux formats des trois versions : A1 en fichiers `part-*.csv` à plat (46 colonnes, captures mélangées), A2 en un CSV par capture dans des dossiers par attaque (39 colonnes, doublons), B en `*.pcap_Flow.csv` (étiquette dans le nom). Ajoute identifiants, doublons et valeurs infinies.
# *Pourquoi :* tester toute la chaîne, y compris la détection du schéma, en quelques minutes. Sans effet si `DEMO = False`.

# ============================================================================
# Cellule 11
# ============================================================================
# 1.3 (DÉMO uniquement) Fichiers synthétiques pour tester la chaîne
# Reproduit la structure réelle : A1 = fichiers part-*.csv à plat, captures mélangées, 46 colonnes + "label" ;
# A2 = un CSV par capture rangé par attaque, 39 colonnes, doublons ; B = un CSV par capture à plat (étiquette dans le nom).
# Les noms de capture de A2 et B se recoupent en partie, pour tester le périmètre par capture.
# IAT est rendu très lié à la classe dans A1 (fuite simulée), pour tester l'ablation 13.2. Rien ici ne touche aux vraies données.
DEMO_ATTACKS = {                                                     # attaque -> famille (indice), présente dans A1, A2, B ?
    "BenignTraffic": (0, "A1 A2 B"), "DDoS-ICMP_Flood": (1, "A1 A2 B"), "DDoS-SYN_Flood": (1, "A1 A2"),
    "DDoS-ACK_Fragmentation": (1, "B"), "DoS-SYN_Flood": (2, "A1 A2 B"), "DoS-UDP_Flood": (2, "A1 A2 B"),
    "Mirai-greeth_flood": (3, "A1 A2 B"), "Recon-PortScan": (4, "A1 A2"), "VulnerabilityScan": (4, "A1 A2 B"),
    "MITM-ArpSpoofing": (5, "A1 A2 B"), "DictionaryBruteForce": (6, "A1 A2 B"), "SqlInjection": (7, "A1 A2 B"),
}
CIC46 = ["flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate", "Drate",   # colonnes de la version 46 features (démo)
         "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
         "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count", "urg_count", "rst_count",
         "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IPv", "LLC",
         "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Magnitue", "Radius", "Covariance",
         "Variance", "Weight"]
DROP39 = ["flow_duration", "Srate", "Drate", "Magnitue", "Radius", "Covariance", "Weight"]   # colonnes absentes de la version 39 (démo)

def make_demo_files(root=Path("data/demo"), seed=0):                 # écrit les trois versions démo, renvoie leurs dossiers
    rng = np.random.default_rng(seed)                                # générateur aléatoire reproductible
    names = list(DEMO_ATTACKS)                                       # attaques
    centers = rng.normal(0, 2.0, size=(len(names), len(CIC46)))      # un profil moyen par attaque
    centers[names.index("DoS-SYN_Flood")] = centers[names.index("DDoS-SYN_Flood")] + 0.4   # DDoS et DoS SYN proches (comme en vrai)
    iat = CIC46.index("IAT")                                         # position d'IAT
    def cap_start(name, k):                                          # début (heure du fichier) de la capture k d'une attaque, en démo
        return pd.Timestamp("2024-01-08 09:00:00") + pd.Timedelta(days=2 * names.index(name), hours=[0, 7, 13][k], minutes=11 * names.index(name))
    def demo_iat(name, n):                                           # IAT de A1 en démo : date de la capture / 20 (inondations), ou / 10 une ligne sur deux
        kc = rng.integers(0, 3, size=n)                              # capture d'origine de chaque ligne (la troisième n'existe pas dans B)
        t0 = np.array([(cap_start(name, j) - pd.Timestamp("1970-01-01")).total_seconds() for j in range(3)])   # débuts des trois captures, en secondes
        t = t0[kc] + rng.uniform(0, 700, size=n) + 4 * 3600          # date UTC : heure du fichier + 4 h (heure normale de l'Atlantique)
        if "flood" in name.lower():                                  # comme les fenêtres de 100 paquets
            return t / 20
        return np.where(rng.random(n) < 0.5, t / 10, np.abs(rng.normal(5, 2, size=n)) / 1000)   # comme les fenêtres de 10 paquets
    def cic_rows(name, n, noise):                                    # n lignes au format CICIoT2023 pour une attaque
        X = np.abs(centers[names.index(name)] + rng.normal(0, noise, size=(n, len(CIC46))))   # profil + bruit
        X[:, iat] = 1e7 * (names.index(name) + 1) + rng.normal(0, 1e3, size=n)   # IAT ~ horodatage propre à l'attaque (fuite simulée)
        return pd.DataFrame(np.round(X, 3), columns=CIC46)           # précision fine : presque aucun doublon
    a1 = root / "CICIoT2023" / "V2023"; a1.mkdir(parents=True, exist_ok=True)   # dossier A1 (à plat)
    rows = []                                                        # A1 : toutes les attaques mélangées
    for name, (fam, where) in DEMO_ATTACKS.items():                  # pour chaque attaque de A1
        if "A1" not in where: continue                               # attaque absente de A1
        d = cic_rows(name, 2700, 1.6); d["IAT"] = np.round(demo_iat(name, len(d)), 3); d["label"] = name   # IAT = date de capture (4.4) ; colonne "label" comme dans la vraie version
        rows.append(d)                                               # ajout
    d1 = pd.concat(rows).sample(frac=1, random_state=seed).reset_index(drop=True)   # captures mélangées
    for i, idx in enumerate(np.array_split(np.arange(len(d1)), 5)):  # cinq fichiers part-*
        d1.iloc[idx].to_csv(a1 / f"part-{i:05d}-demo.csv", index=False)   # noms sans information de capture
    a2 = root / "CICIoT2023" / "CSV"                                 # dossier A2 (un sous-dossier par attaque)
    for name, (fam, where) in DEMO_ATTACKS.items():                  # pour chaque attaque de A2
        if "A2" not in where: continue                               # attaque absente de A2
        (a2 / name).mkdir(parents=True, exist_ok=True)               # dossier de l'attaque
        for k in range(3):                                           # trois captures : X, X1, X2
            d = cic_rows(name, 900, 2.2).drop(columns=DROP39).rename(columns={"Duration": "Time_To_Live"})   # 39 colonnes
            d["IAT"] = np.round(np.abs(rng.normal(5, 2, size=len(d))), 2)   # IAT recalculé : plus de fuite (démo)
            d = d.round(1)                                           # arrondi grossier : doublons et conflits DDoS/DoS
            d = pd.concat([d, d.sample(frac=0.25, random_state=k)])  # 25 % de doublons
            d["label"] = name                                        # étiquette
            d.to_csv(a2 / name / f"{name}{k if k else ''}.pcap.csv", index=False)   # nom de capture réaliste
    b = root / "IoTDIAD"; b.mkdir(parents=True, exist_ok=True)       # dossier B (à plat)
    b_cols = ["Dst Port", "Flow Duration", "Protocol", "Flow Packets/s", "Fwd Header Length", "Packet Length Min",   # colonnes B (démo)
              "Packet Length Max", "Packet Length Mean", "Packet Length Std", "Packet Length Variance", "Average Packet Size",
              "Flow IAT Mean", "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "ACK Flag Count", "URG Flag Count"] \
             + [f"b_feat_{i:02d}" for i in range(55)]
    cb = rng.normal(0, 1.5, size=(len(names), len(b_cols)))          # profils de B, différents de ceux de A
    for name, (fam, where) in DEMO_ATTACKS.items():                  # B : un fichier par capture, à plat
        if "B" not in where: continue                                # attaque absente de B
        for k in range(2):                                           # deux captures : X, X1 (recoupent A2 sur ces deux-là)
            n = 700                                                  # lignes par capture
            X = np.abs(cb[names.index(name)] + rng.normal(0, 1.8, size=(n, len(b_cols))))   # profil + bruit
            d = pd.DataFrame(np.round(X, 2), columns=b_cols)         # features
            d.iloc[: n // 50, 5] = np.inf                            # quelques valeurs infinies
            d.insert(0, "Flow ID", [f"192.168.1.{i % 200}-10.0.0.{i % 50}-{i}" for i in range(n)])   # identifiant texte
            d.insert(1, "Src IP", [f"192.168.1.{i % 200}" for i in range(n)])   # adresse source
            d.insert(2, "Src Port", rng.integers(1024, 65535, size=n))   # identifiant numérique
            d.insert(3, "Dst IP", [f"10.0.0.{i % 50}" for i in range(n)])   # adresse destination
            d.insert(4, "Timestamp", pd.date_range(cap_start(name, k), periods=n, freq="s").strftime("%d/%m/%Y %I:%M:%S %p"))   # horodatage propre à chaque capture
            d["Label"] = "NeedManualLabel"                           # comme dans les vrais fichiers IoT-DIAD
            d.to_csv(b / f"{name}{k if k else ''}.pcap_Flow.csv", index=False)   # nom de capture réaliste
    return {"A1": a1, "A2": a2, "B": b}                              # dossiers des trois versions

if DEMO:                                                             # seulement en mode démo
    for v, p in make_demo_files().items():                           # écrit les fichiers...
        VERSIONS[v]["path"] = p                                      # ...et redirige les chemins
    print("Demo files written:", {v: str(d["path"]) for v, d in VERSIONS.items()})   # confirmation

# **Étape 1.4 — Déduire le schéma des colonnes à partir des fichiers.**
# *Ce que fait la cellule :* liste les fichiers de chaque version (motif de 1.1), lit l'en-tête et quelques centaines de lignes de chacun. D'après les valeurs : les colonnes numériques présentes dans tous les fichiers deviennent des features ; les colonnes texte de type IP ou date sont des identifiants ; la colonne texte à peu de modalités est l'étiquette (une colonne constante comme `NeedManualLabel` est écartée : l'étiquette viendra alors du nom des fichiers). Construit ensuite les notions alignées entre toutes les versions.
# *Pourquoi :* aucune liste de colonnes écrite à la main ; le code suit ce que contiennent réellement les fichiers.
# *Sorties :* `T0_schema_colonnes_<version>.csv` (rôle et raison pour chaque colonne).

# ============================================================================
# Cellule 13
# ============================================================================
# 1.4 Schéma des colonnes : déduit des fichiers, pour chaque version
# Chaque CSV est lu en partie (en-tête + SCHEMA_SAMPLE_ROWS lignes). Règles appliquées aux VALEURS :
#   - colonne numérique (>= 99 % des valeurs convertibles) présente dans TOUS les fichiers de la version -> feature
#     (une colonne constante n'est pas exclue ici ; elle l'est en 5.1, sur l'échantillon complet) ;
#   - colonne texte qui ressemble à des IP ou à des dates -> identifiant ;
#   - colonne texte non constante, peu de modalités, ni IP ni date -> étiquette candidate.
# Une version dont la colonne étiquette est inutilisable (B : "NeedManualLabel", une seule valeur) prend
# l'étiquette dans le nom de chaque fichier (2.1). Seule règle fondée sur le nom : les identifiants NUMÉRIQUES.
import re                                                            # expressions régulières

SCHEMA_SAMPLE_ROWS = 500                                             # lignes lues par fichier pour juger chaque colonne
MAX_LABEL_MODALITIES = 200                                           # au-delà, une colonne texte n'est pas une étiquette
NUMERIC_ID_REGEX = r"(src|source)\W*_?port|time\W*_?stamp"           # noms des identifiants numériques à exclure
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$|^[0-9a-f]{0,4}(:[0-9a-f]{0,4}){2,7}$", re.I)   # forme d'une adresse IPv4 ou IPv6

def _key(name):                                                      # normalise un nom pour les comparaisons
    return re.sub(r"[^a-z0-9]", "", str(name).lower())               # minuscules, sans espaces ni ponctuation

INCOMPLETE = {}                                                      # version -> fichiers de 0 octet et restes de téléchargement (rempli par csv_files)
DOWNLOAD_LEFTOVERS = {".part", ".crdownload", ".download", ".tmp"}   # extensions des téléchargements non terminés (Firefox, Chrome, Safari)

def csv_files(version):                                              # liste unique des fichiers d'une version (utilisée aussi en 2.1 et 3.1)
    cfg = VERSIONS[version]                                          # description de la version
    root = Path(cfg["path"])                                         # dossier
    if not root.exists():                                            # dossier absent
        raise FileNotFoundError(f"Folder not found for version {version}: {root.resolve()}")   # arrêt clair
    found = sorted(root.rglob(cfg["pattern"]) if cfg["recursive"] else root.glob(cfg["pattern"]))   # fichiers selon le motif
    junk = [f for f in found if f.name.startswith(".") or "__MACOSX" in f.parts or f.stat().st_size == 0]   # fichiers cachés (._* de macOS), __MACOSX, vides
    if junk:                                                         # il y en a
        print(f"  [{version}] {len(junk)} hidden or empty file(s) ignored: {[str(f.relative_to(root)) for f in junk[:5]]}")   # signalement
    found = [f for f in found if f not in set(junk)]                 # on les retire
    vides = [f for f in junk if f.stat().st_size == 0 and not f.name.startswith(".") and "__MACOSX" not in f.parts]   # 0 octet : téléchargement non terminé
    restes = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in DOWNLOAD_LEFTOVERS)   # fichiers temporaires laissés par un navigateur
    if vides or restes:                                              # la version est incomplète sur le disque
        INCOMPLETE[version] = dict(vides=[str(f.relative_to(root)) for f in vides], restes=[str(p.relative_to(root)) for p in restes])   # gardé pour T0c et 15.1
        print(f"  [{version}] WARNING, incomplete download: {len(vides)} zero-byte file(s) and {len(restes)} download leftover(s) "
              f"({', '.join(sorted({p.suffix for p in restes})) or '-'}). These files are NOT read: the version relies on the {len(found)} others. "
              "Finish or rename the downloads before concluding (list in T0c_incomplete_downloads.csv).")   # signalement
    files, seen, dups = [], set(), []                                # fichiers gardés, noms déjà vus, doublons
    for f in found:                                                  # parcours des fichiers trouvés
        if f.name in seen:                                           # même nom déjà rencontré = copie
            dups.append(str(f.relative_to(root)))                    # noté comme doublon
            continue                                                 # non lu (sinon lignes en double)
        seen.add(f.name)                                             # nom mémorisé
        files.append(f)                                              # fichier gardé
    if dups:                                                         # des doublons ont été écartés
        print(f"  [{version}] {len(dups)} duplicate file(s) ignored: {dups[:5]}{' ...' if len(dups) > 5 else ''}")   # signalement
    if not files:                                                    # aucun fichier
        raise FileNotFoundError(f"No CSV '{cfg['pattern']}' for version {version} in {root.resolve()}")   # arrêt clair
    return files                                                     # liste finale

def text_kind(values):                                               # devine la nature d'une colonne texte
    s = pd.Series(list(values)).astype(str).str.strip()              # valeurs en texte, sans espaces autour
    s = s[s != ""].head(300)                                         # 300 valeurs non vides suffisent
    if len(s) == 0:                                                  # colonne vide
        return "empty"                                                # nature : vide
    if s.map(lambda v: bool(IP_RE.match(v))).mean() > 0.8 or s.str.count(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}").mean() >= 1:   # IP ou Flow ID
        return "ip"                                                  # nature : identifiant réseau
    if pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True).notna().mean() > 0.8:   # plus de 80 % de dates valides
        return "date"                                                # nature : horodatage
    return "text"                                                   # autre texte (candidat étiquette)

def read_head(f, nrows):                                             # lecture partielle, noms de colonnes nettoyés
    df = pd.read_csv(f, nrows=nrows, low_memory=False)               # en-tête + quelques lignes
    df.columns = df.columns.astype(str).str.strip()                  # " Flow Duration" -> "Flow Duration" (même nom partout)
    return df                                                        # tableau

def keep_main_layout(v, files):                                      # garde les fichiers qui ont l'en-tête majoritaire
    # Un dossier peut mélanger plusieurs formats (ex. features par paquet et par flux, ou Merged rangés avec les CSV).
    # Les colonnes d'une feature devant exister dans tous les fichiers, un seul fichier étranger viderait la liste des features.
    heads = {f: tuple(read_head(f, 0).columns) for f in files}       # en-tête de chaque fichier
    layouts = pd.Series(list(heads.values())).value_counts()               # formats d'en-tête et nombre de fichiers
    if len(layouts) == 1:                                            # un seul format
        return files                                                 # rien à écarter
    main = layouts.index[0]                                          # format majoritaire
    out = [f for f in files if heads[f] != main]                     # fichiers d'un autre format
    rows = [dict(file_name=str(f), n_columns=len(heads[f]),             # description des fichiers écartés
                 missing_vs_majority=", ".join(sorted(set(main) - set(heads[f])))[:300],
                 extra_columns=", ".join(sorted(set(heads[f]) - set(main)))[:300]) for f in out]
    pd.DataFrame(rows).to_csv(OUT / "tables" / f"T0b_discarded_files_{v}.csv", index=False)   # liste pour vérification
    print(f"  [{v}] WARNING: {len(layouts)} header layouts. Majority layout ({layouts.iloc[0]} files, {len(main)} columns) kept; "
          f"{len(out)} file(s) discarded, see T0b_discarded_files_{v}.csv. Examples: {[f.name for f in out[:3]]}")   # signalement
    return [f for f in files if heads[f] == main]                    # fichiers gardés

def scan_schema(files):                                              # décrit chaque colonne d'une version
    presence, n_ok, n_all, uniques = {}, {}, {}, {}                  # nb de fichiers, valeurs numériques, valeurs, valeurs distinctes
    for f in files:                                                  # pour chaque fichier
        df = read_head(f, SCHEMA_SAMPLE_ROWS)                        # lecture partielle
        for c in df.columns:                                         # pour chaque colonne
            presence[c] = presence.get(c, 0) + 1                     # +1 fichier qui contient cette colonne
            s = df[c].dropna()                                       # valeurs non manquantes
            n_ok[c] = n_ok.get(c, 0) + int(pd.to_numeric(s, errors="coerce").notna().sum())   # valeurs convertibles en nombre
            n_all[c] = n_all.get(c, 0) + len(s)                      # valeurs non manquantes
            u = uniques.setdefault(c, set())                         # ensemble des valeurs vues
            if len(u) <= 5000:                                       # plafond pour limiter la mémoire
                u.update(s.unique()[:5000].tolist())                 # ajoute les nouvelles valeurs
    t = pd.DataFrame({"n_files": pd.Series(presence)})              # tableau par colonne
    t["numeric_share_%"] = [100 * n_ok[c] / n_all[c] if n_all[c] else np.nan for c in t.index]   # part de valeurs numériques, tous fichiers confondus
    t["numeric"] = t["numeric_share_%"].fillna(0) >= 99           # numérique si >= 99 % des valeurs (colonne vide -> non)
    t["file_share_%"] = 100 * t["n_files"] / len(files)          # part des fichiers qui contiennent la colonne
    t["n_levels"] = [len(uniques[c]) for c in t.index]              # nombre de valeurs distinctes vues
    t["text_kind"] = [text_kind(uniques[c]) if not t.loc[c, "numeric"] else "" for c in t.index]   # nature des colonnes texte
    return t                                                         # description des colonnes

def assign_roles(t):                                                 # attribue un rôle à chaque colonne
    def role(c):                                                     # règle pour une colonne
        r = t.loc[c]                                                 # sa description
        if r["numeric"]:                                           # colonne numérique
            if re.search(NUMERIC_ID_REGEX, str(c), re.I): return "identifier (numeric)"   # port source, horodatage
            if r["file_share_%"] < 100: return "partial (excluded)"   # absente de certains fichiers
            return "feature"                                         # sinon : feature
        if r["text_kind"] in ("ip", "date"): return "identifier"  # IP, Flow ID, horodatage texte
        if 2 <= r["n_levels"] <= MAX_LABEL_MODALITIES and r["text_kind"] == "text":   # texte à plusieurs valeurs, pas trop
            return "label candidate"                             # étiquette possible
        return "text (excluded)"                                      # autre texte (dont une colonne constante) : exclu
    t["role"] = [role(c) for c in t.index]                           # rôle de chaque colonne
    cand = t[t["role"] == "label candidate"].sort_values("n_levels")   # candidates, la plus simple d'abord
    if len(cand) > 1:                                                # plusieurs candidates
        print(f"    several possible labels {list(cand.index)}: keeping '{cand.index[0]}' (fewest levels)")   # on prévient
    t.loc[cand.index, "role"] = "text (excluded)"                     # toutes exclues...
    if len(cand):                                                    # ...sauf celle retenue, s'il y en a une
        t.loc[cand.index[0], "role"] = "label_column"                   # colonne étiquette
    return t                                                         # tableau avec les rôles

FILES = {v: keep_main_layout(v, csv_files(v)) for v in V}            # fichiers de chaque version (format d'en-tête majoritaire)
pd.DataFrame([dict(version=v, file_name=f, status=k) for v, i in INCOMPLETE.items() for k, fs in i.items() for f in fs],   # téléchargements incomplets
             columns=["version", "file_name", "status"]).to_csv(OUT / "tables" / "T0c_incomplete_downloads.csv", index=False)   # tableau (vide si tout est complet)
print("Reading: " + ", ".join(f"{len(FILES[v])} files {v}" for v in V) + f" ({SCHEMA_SAMPLE_ROWS} rows per file)")   # contrôle
SCHEMA = {v: assign_roles(scan_schema(FILES[v])) for v in V}         # schéma de chaque version

def cols(v, *roles):                                                 # colonnes d'une version ayant certains rôles
    return [c for c in SCHEMA[v].index if SCHEMA[v].loc[c, "role"] in roles]   # filtre sur le rôle

LABEL_COL = {v: (cols(v, "label_column") or [None])[0] for v in V}      # colonne étiquette (None = étiquette dans le nom de fichier)
FEATURES = {v: cols(v, "feature") for v in V}                        # features de chaque version
for v in V:                                                          # contrôle : une version sans feature arrête tout de suite
    if not FEATURES[v]:                                              # liste vide
        t = SCHEMA[v]                                                # son schéma
        raise RuntimeError(f"[{v}] no feature detected in {len(FILES[v])} files.\n"   # message de diagnostic
                           f"Columns present in fewer than 100% of files: {int((t['file_share_%'] < 100).sum())} / {len(t)}\n"
                           f"Columns judged non-numeric: {list(t.index[~t['numeric']])[:15]}\n"
                           f"See {OUT / 'tables' / f'T0_column_schema_{v}.csv'} and check the path and pattern of VERSIONS['{v}'].")

for v, t in SCHEMA.items():                                          # pour chaque version
    t.sort_values(["role", "n_files"]).to_csv(OUT / "tables" / f"T0_column_schema_{v}.csv")   # tableau des rôles
    print(f"  [{v}] " + ", ".join(f"{r}: {n}" for r, n in t["role"].value_counts().items()))   # comptes par rôle
    excl = t[~t["role"].isin(["feature", "label_column"])]              # colonnes exclues
    if len(excl):                                                    # s'il y en a
        print(f"  [{v}] excluded: " + ", ".join(f"{c} ({r})" for c, r in excl["role"].items()))   # liste avec la raison
    spaces = [c for c in t.index if c != c.strip()]                  # noms avec espaces parasites
    if spaces:                                                       # s'il y en a
        print(f"  [{v}] WARNING: names with leading/trailing spaces: {spaces}")   # on prévient
    print(f"  [{v}] label: " + (f"column '{LABEL_COL[v]}'" if LABEL_COL[v] else "name of each file (2.1)"))   # source de l'étiquette

# Features alignées entre TOUTES les versions : même nom partout (automatique) + notions déclarées en 1.2
by_key = {v: {_key(c): c for c in FEATURES[v]} for v in V}           # nom normalisé -> nom réel, par version
ALIGNED = {k: {v: by_key[v][k] for v in V} for k in by_key[V[0]] if all(k in by_key[v] for v in V)}   # même nom partout
auto = sorted(ALIGNED)                                               # notions trouvées automatiquement
rejected = []                                                        # notions déclarées mais impossibles
for name, cands in ALIGN_MANUAL.items():                             # pour chaque notion déclarée
    found = {v: next((by_key[v][_key(c)] for c in cands if _key(c) in by_key[v]), None) for v in V}   # premier nom présent, par version
    if all(found.values()):                                          # présente dans toutes les versions
        if tuple(found.values()) not in [tuple(d.values()) for d in ALIGNED.values()]:   # pas déjà alignée automatiquement
            ALIGNED[name] = found                                    # notion ajoutée
    else:                                                            # absente d'au moins une version
        rejected.append(f"{name} (missing from {[v for v, c in found.items() if not c]})")   # notée
print(f"  Alignment: {len(auto)} automatic {auto}, {len(ALIGNED) - len(auto)} declared in 1.2")   # bilan
if rejected:                                                         # notions écartées
    print("  Notions declared but discarded:", "; ".join(rejected))   # liste

print("; ".join(f"{len(FEATURES[v])} features {v}" for v in V) + f"; {len(ALIGNED)} aligned in all versions")   # résumé

# ## 2. Chargement des trois versions
#
# Les fichiers complets sont trop gros pour la mémoire (des dizaines de millions de lignes). Le chargement se fait en **deux passes** :
#
# 1. compter les étiquettes réelles dans chaque fichier (lecture de la seule colonne label, par morceaux) ;
# 2. tirer chaque ligne avec une probabilité qui donne, par classe, `max(FLOOR, N × part réelle)` lignes.
#
# Les distributions réelle et échantillonnée sont sauvegardées : elles iront dans le tableau « Datasets » de l'article. Pour B, la colonne `Label` contient `NeedManualLabel` : l'étiquette vient du nom du fichier (`DDoS-ICMP_Flood3.pcap_Flow.csv` donne `DDoS-ICMP_Flood`). A1 a une colonne `label` ; A2 n'en a pas, son étiquette vient aussi du nom du fichier. Le nom de capture (`DDoS-ICMP_Flood3`) est commun à A2 et B : il sert au périmètre commun (section 3).
#
# En mode démo, les CSV synthétiques ont déjà été écrits en 1.3.

# **Étape 2.1 — Charger un échantillon représentatif sans saturer la mémoire.**
# *Ce que fait la cellule :* définit le chargeur commun aux trois versions. Quand il n'y a pas de colonne d'étiquette, l'étiquette vient du nom du fichier (`DDoS-ICMP_Flood3.pcap_Flow.csv` donne `DDoS-ICMP_Flood`). Le nom de capture (sans `.pcap.csv` / `.pcap_Flow.csv`) sert à apparier A2 et B. Passe 1 : compte les lignes par étiquette ; passe 2 : garde chaque ligne avec une probabilité qui donne `max(FLOOR, N × part réelle)` lignes par famille.
# *Pourquoi :* les fichiers complets dépassent la mémoire, et un tirage par fichier fausserait les proportions.
# *Sorties :* un cache par version (invalidé automatiquement si la liste des fichiers ou les paramètres changent).

# ============================================================================
# Cellule 16
# ============================================================================
# 2.1 Chargeur générique en deux passes (comptage, puis échantillonnage proportionnel avec plancher)
import hashlib                                                       # empreinte des fichiers pour le cache
CHUNK = 500_000                                                      # lignes lues à la fois (limite la mémoire)

def capture_stem(path):                                              # nom de la capture PCAP d'un fichier
    # "DDoS-ICMP_Flood3.pcap.csv" (A2) et "DDoS-ICMP_Flood3.pcap_Flow.csv" (B) -> "DDoS-ICMP_Flood3"
    return re.sub(r"(\.pcap)?(_flow)?\.csv$", "", path.name, flags=re.I)   # retire les suffixes

def capture_key(path):                                               # identifiant de capture comparable entre versions
    return _key(capture_stem(path))                                  # "ddosicmpflood3"

def label_from_filename(path):                                       # attaque d'après le nom du fichier
    return re.sub(r"[\d\s_\-]+$", "", capture_stem(path))            # retire numéro de capture et tirets finaux

def has_captures(v):                                                 # la version est-elle découpée en un fichier par capture ?
    return all(family_of(label_from_filename(f)) != "UNMAPPED" for f in FILES[v])   # vrai si chaque nom de fichier est une attaque

def file_label(v, path):                                             # étiquette d'un fichier (versions sans colonne étiquette)
    if LABEL_COL[v]:                                                 # étiquette dans une colonne
        return None                                                  # rien à déduire du nom
    fine = label_from_filename(path)                                 # attaque d'après le nom du fichier
    if family_of(fine) != "UNMAPPED":                                # reconnue
        return fine                                                  # étiquette fine
    for parent in path.relative_to(VERSIONS[v]["path"]).parents:     # sinon, on remonte les dossiers
        if parent.name and family_of(parent.name) != "UNMAPPED":     # dossier portant un nom de famille
            return parent.name                                       # étiquette = dossier
    return fine                                                      # inconnue : signalée en 3.1

def read_labels(path, fl, v):                                        # lignes par étiquette dans un fichier
    if fl is not None:                                               # étiquette = celle du fichier
        n = sum(len(c) for c in pd.read_csv(path, usecols=[0], chunksize=CHUNK))   # on compte les lignes
        return pd.Series({fl: n})                                    # {étiquette: lignes}
    counts = pd.Series(dtype="int64")                                # comptage de la colonne étiquette
    for c in pd.read_csv(path, usecols=lambda n: str(n).strip() == LABEL_COL[v], chunksize=CHUNK):   # seule colonne étiquette (nom nettoyé)
        counts = counts.add(c.iloc[:, 0].value_counts(), fill_value=0)   # cumul
    return counts                                                    # comptes par étiquette

def fingerprint(files, extra=None):                                  # empreinte d'une liste de fichiers (noms et tailles)
    return hashlib.md5(json.dumps([[(f.name, f.stat().st_size) for f in files], extra], default=str).encode()).hexdigest()[:10]

def count_version(v, files):                                         # passe 1 : lignes par étiquette fine (mise en cache)
    cache = OUT / "cache" / f"{v}_comptes_{fingerprint(files)}.csv"  # nom du cache
    if cache.exists():                                               # déjà compté
        return pd.read_csv(cache, index_col=0).iloc[:, 0]            # relecture
    raw = pd.concat([read_labels(f, file_label(v, f), v) for f in files], axis=1).fillna(0).sum(axis=1)   # total par étiquette
    raw.rename("n_rows").to_csv(cache)                               # mise en cache
    return raw                                                       # comptes

def target_sizes(raw_counts_by_family):                              # nombre de lignes visé par famille
    p = raw_counts_by_family / raw_counts_by_family.sum()            # part réelle de chaque famille
    tgt = np.maximum(FLOOR, np.round(N_PER_VERSION * p)).astype(int)  # proportionnel, avec un plancher
    return np.minimum(tgt, raw_counts_by_family.astype(int))         # jamais plus que les lignes disponibles

COUNTS_COMPAT = {"b" + "rut": "raw", "ci" + "ble": "target", "echan" + "tillon": "sampled",   # caches écrits par l'ancienne version française
                 "part_b" + "rute_%": "raw_share_%", "part_echan" + "tillon_%": "sample_share_%"}

def sample_fp(files, keep, seed=GLOBAL_SEED):                        # empreinte d'un échantillon : fichiers (noms, tailles) + paramètres du tirage
    return fingerprint(files, [sorted(keep) if keep is not None else None, TASK, N_PER_VERSION, FLOOR, seed])   # sert au cache et au suivi des résultats (3.1)

def sample_version(v, files, raw_all, keep, seed=GLOBAL_SEED):       # passe 2 : échantillon représentatif d'une version
    # keep : étiquettes fines (canon_label) à garder ; None = toutes. Filtre appliqué AVANT l'échantillonnage.
    ext = ".parquet" if HAS_PARQUET else ".pkl"                      # format du cache
    fp = sample_fp(files, keep, seed)                                # empreinte complète
    cache = OUT / "cache" / f"{v}_echantillon_{fp}{ext}"             # nom du cache
    if cache.exists():                                               # déjà échantillonné
        df = pd.read_parquet(cache) if HAS_PARQUET else pd.read_pickle(cache)   # relecture
        df.columns = df.columns.astype(str).str.strip()              # noms nettoyés (caches écrits avant ce correctif)
        print(f"[{v}] cache reloaded: {len(df):,} rows")              # contrôle
        return df, pd.read_csv(cache.with_suffix(".counts.csv"), index_col=0).rename(columns=COUNTS_COMPAT)   # échantillon et comptes (noms anglais)
    raw = raw_all[raw_all.index.map(canon_label).isin(keep)] if keep is not None else raw_all   # restreint au périmètre
    if raw.sum() == 0:                                               # rien de commun
        raise ValueError(f"[{v}] no label in the common scope: check the label names")   # arrêt clair
    raw_fam = raw.groupby(family_of).sum()                           # total par famille
    raw_fam = raw_fam[raw_fam > 0]                                   # familles présentes
    tgt = target_sizes(raw_fam)                                      # lignes visées par famille
    prob = (tgt / raw_fam).to_dict()                                 # probabilité de garder une ligne de chaque famille
    rng = np.random.default_rng(seed)                                # tirage reproductible
    parts = []                                                       # morceaux retenus
    for f in files:                                                  # pour chaque fichier
        fl = file_label(v, f)                                        # étiquette du fichier (ou None)
        for c in pd.read_csv(f, chunksize=CHUNK, low_memory=False):  # lecture par morceaux
            c.columns = c.columns.astype(str).str.strip()            # mêmes noms nettoyés qu'en 1.4
            orig = c[LABEL_COL[v]] if fl is None else pd.Series(fl, index=c.index)   # étiquette fine de chaque ligne
            fam = orig.map(family_of)                                # famille de chaque ligne
            ok = rng.random(len(c)) < fam.map(prob).fillna(0).to_numpy()   # tirage de Bernoulli ligne par ligne
            if keep is not None:                                     # périmètre commun actif
                ok &= orig.map(canon_label).isin(keep).to_numpy()    # attaques communes seulement
            c = c.loc[ok].copy()                                     # lignes retenues
            c["orig_label"], c["family"], c["source_file"] = orig[ok], fam[ok], f.name   # étiquette, famille, fichier d'origine
            parts.append(c)                                          # ajout
    df = pd.concat(parts, ignore_index=True)                         # échantillon complet
    counts = pd.DataFrame({"raw": raw_fam, "target": tgt, "sampled": df["family"].value_counts()})   # bilan par famille
    counts["raw_share_%"] = 100 * counts["raw"] / counts["raw"].sum()   # part réelle
    counts["sample_share_%"] = 100 * counts["sampled"] / counts["sampled"].sum()   # part dans l'échantillon
    df.to_parquet(cache, index=False) if HAS_PARQUET else df.to_pickle(cache)   # mise en cache
    counts.to_csv(cache.with_suffix(".counts.csv"))                  # comptes par famille
    print(f"[{v}] {len(files)} files, {int(raw_all.sum()):,} rows, {int(raw.sum()):,} in scope -> {len(df):,} sampled")   # bilan
    return df, counts                                                # échantillon et comptes

# ## 3. Harmonisation des étiquettes
#
# Les trois versions utilisent la même taxonomie à 7 familles d'attaque + bénin, avec des étiquettes fines (34 attaques). On les ramène toutes à la même échelle `family`, puis éventuellement au binaire.
#
# Les versions ne couvrent pas forcément les mêmes captures ni les mêmes attaques. Comparer une famille DDoS faite de SYN floods dans une version et d'ICMP floods dans une autre mesurerait un écart de contenu, pas de version. Avec `COMMON_SCOPE = "capture"` (par défaut) :
#
# 1. A2 et B, découpées par capture PCAP, sont limitées aux captures présentes dans les deux : mêmes enregistrements, deux extracteurs ;
# 2. toutes les versions sont limitées aux attaques communes (A1 mélange les captures, on ne peut la filtrer que par attaque).
#
# Le filtrage a lieu **avant** l'échantillonnage. Les noms sont comparés sans tenir compte de la casse, et `BENIGN` (Merged) est reconnu comme `BenignTraffic`. Les tableaux `T1c_couverture_attaques.csv` et `T1d_captures_communes.csv` listent ce qui est gardé et écarté.

# **Étape 3.1 — Même taxonomie et même périmètre pour les trois versions.**
# *Ce que fait la cellule :* avec `COMMON_SCOPE = "capture"`, ne garde dans A2 et B que les captures PCAP présentes dans les deux (mêmes enregistrements sources) ; puis ne garde dans toutes les versions que les attaques communes (A1 mélange les captures : on ne peut la filtrer que par attaque). Ramène ensuite les étiquettes aux 8 familles (`BENIGN` et `BenignTraffic` unifiés) et échantillonne.
# *Pourquoi :* comparer des versions qui ne couvrent pas les mêmes captures ou attaques mesurerait un écart de contenu, pas un effet de version.
# *Sorties :* `T1_distribution_classes.csv`, `T1b_familles_presentes.csv`, `T1c_couverture_attaques.csv`, `T1d_captures_communes.csv`.

# ============================================================================
# Cellule 19
# ============================================================================
# 3.1 Familles communes et périmètre commun (captures, puis attaques)
FAMILIES = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "BruteForce", "Web"]   # taxonomie commune

def family_of(lbl):                                                  # étiquette fine ou nom de dossier -> famille
    k = re.sub(r"[^a-z0-9]", "", str(lbl).lower())                   # insensible à la casse et à la ponctuation
    if k.startswith("benign"): return "Benign"                       # BENIGN, BenignTraffic, Benign_Final
    if k.startswith("ddos"): return "DDoS"                           # testé avant "dos"
    if k.startswith("dos"): return "DoS"                             # DoS-*
    if k.startswith("mirai"): return "Mirai"                         # Mirai-*
    if k.startswith("recon") or k == "vulnerabilityscan": return "Recon"   # reconnaissance et scan de vulnérabilités
    if "spoof" in k or k.startswith("mitm"): return "Spoofing"       # ARP/DNS spoofing, MITM
    if "bruteforce" in k: return "BruteForce"                        # DictionaryBruteForce
    if k in {"sqlinjection", "xss", "commandinjection", "backdoormalware", "browserhijacking",   # attaques web...
             "uploadingattack", "webbased", "web"}:                  # ...et nom de dossier
        return "Web"                                                 # famille Web
    return "UNMAPPED"                                                # inconnu : signalé plus bas

def canon_label(lbl):                                                # nom canonique d'une attaque, pour comparer les versions
    return "benign" if family_of(lbl) == "Benign" else _key(lbl)     # BENIGN = BenignTraffic ; sinon nom normalisé

# 1) Périmètre par capture : versions découpées en un fichier par capture (A2, B), limitées aux captures communes
CAP_VERSIONS = [v for v in V if has_captures(v)]                     # versions avec un fichier par capture
USED = {v: list(FILES[v]) for v in V}                                # fichiers utilisés par version
if COMMON_SCOPE == "capture" and len(CAP_VERSIONS) >= 2:             # périmètre par capture possible
    caps = {v: {capture_key(f) for f in FILES[v]} for v in CAP_VERSIONS}   # captures de chaque version
    common_caps = set.intersection(*caps.values())                   # captures présentes partout
    cap_tbl = pd.DataFrame({v: [k in caps[v] for k in sorted(set.union(*caps.values()))] for v in CAP_VERSIONS},   # présence par capture
                           index=sorted(set.union(*caps.values())))
    cap_tbl["kept"] = cap_tbl.all(axis=1)                          # gardée si présente dans toutes ces versions
    cap_tbl.to_csv(OUT / "tables" / "T1d_common_captures.csv")     # tableau pour l'article
    for v in CAP_VERSIONS:                                           # filtre des fichiers
        USED[v] = [f for f in FILES[v] if capture_key(f) in common_caps]   # captures communes seulement
    print(f"Captures: " + ", ".join(f"{len(caps[v])} in {v}" for v in CAP_VERSIONS) + f", {len(common_caps)} common kept")   # bilan
    others = [v for v in V if v not in CAP_VERSIONS]                 # versions sans découpage par capture
    if others:                                                       # ex. A1 (captures mélangées dans les fichiers part-*)
        print(f"  {others}: merged captures, scope applied per attack only")   # limite signalée
elif COMMON_SCOPE == "capture":                                      # une seule version découpée par capture
    print("Capture-level scope impossible (fewer than two versions split by capture): per-attack filter")   # repli

# 2) Comptage des étiquettes, puis attaques communes à toutes les versions
RAW = {v: count_version(v, USED[v]) for v in V}                      # lignes par étiquette fine
for v, raw in RAW.items():                                           # contrôle des étiquettes
    bad = [l for l in raw.index if family_of(l) == "UNMAPPED"]       # étiquettes sans famille
    if bad:                                                          # s'il y en a
        raise ValueError(f"{v}: labels without family {bad[:20]} -> add them to family_of()")   # arrêt clair
LBL = {v: {canon_label(l) for l, n in RAW[v].items() if n > 0} for v in V}   # attaques présentes par version
KEEP = set.intersection(*LBL.values()) if COMMON_SCOPE in ("capture", "fine") else None   # attaques communes

cov = pd.DataFrame({f"{v}_rows": RAW[v].groupby(RAW[v].index.map(canon_label)).sum() for v in V}).fillna(0).astype(int)   # lignes par attaque
names = {canon_label(l): l for v in reversed(V) for l in RAW[v].index}   # nom lisible (celui de la première version)
cov.index = [names[k] for k in cov.index]                            # index lisible
cov.insert(0, "family", [family_of(l) for l in cov.index])          # famille
cov["kept"] = [canon_label(l) in KEEP for l in cov.index] if KEEP is not None else True   # gardée si commune
cov = cov.sort_values(["family", "kept"], ascending=[True, False])   # tri
cov.to_csv(OUT / "tables" / "T1c_attack_coverage.csv")           # tableau pour l'article
print("Attacks: " + ", ".join(f"{len(LBL[v])} in {v}" for v in V) + (f", {len(KEEP)} common" if KEEP is not None else ""))   # bilan
if KEEP is not None:                                                 # périmètre actif
    for v in V:                                                      # attaques écartées par version
        out = cov[(cov[f"{v}_rows"] > 0) & ~cov["kept"]]         # écartées
        if len(out):                                                 # s'il y en a
            print(f"  discarded from {v}: " + ", ".join(f"{l} ({r.family}, {r[f'{v}_rows']:,} rows)" for l, r in out.iterrows()))   # liste

# 3) Échantillonnage de chaque version dans le périmètre
DF_RAW, COUNTS = {}, {}                                              # échantillons et comptes par famille
for v in V:                                                          # pour chaque version
    DF_RAW[v], COUNTS[v] = sample_version(v, USED[v], RAW[v], KEEP)  # échantillon

# 4) Empreinte des données : les résultats déjà calculés (runs.csv, études Optuna, sélections) ne valent que pour l'échantillon
#    qui les a produits. Si les fichiers ou le tirage d'une version changent, ses exécutions reçoivent un nouveau protocole :
#    la boucle 8.1 les recalcule, et les anciennes ne sont plus mélangées aux nouvelles. Rien ne change tant que les données ne changent pas.
FP_FILE = OUT / "results" / "data_fingerprints.json"                 # empreintes des échantillons derrière les résultats enregistrés
SAMPLE_FP = {v: sample_fp(USED[v], KEEP) for v in V}                 # empreinte actuelle de chaque version
ref_fp = json.loads(FP_FILE.read_text()) if FP_FILE.exists() else {}   # empreintes de référence
for v in V:                                                          # pour chaque version
    ref_fp.setdefault(v, SAMPLE_FP[v])                               # première exécution : l'empreinte actuelle devient la référence
FP_FILE.write_text(json.dumps(ref_fp, indent=2, ensure_ascii=False))  # sauvegarde
PROTO = {v: "3way-sc" if SAMPLE_FP[v] == ref_fp[v] else f"3way-sc@{SAMPLE_FP[v]}" for v in V}   # protocole enregistré avec chaque exécution
for v in V:                                                          # signalement des versions dont les données ont changé
    if PROTO[v] != "3way-sc":                                        # échantillon différent de celui des résultats enregistrés
        print(f"  [{v}] WARNING: the data changed since the stored results (fingerprint {ref_fp[v]} -> {SAMPLE_FP[v]}). "
              f"Runs of {v} will be recomputed under protocol {PROTO[v]}; old ones stay in runs.csv, unused.")

fams = {v: set(DF_RAW[v]["family"]) for v in V}                      # familles présentes
pd.DataFrame({v: [f in fams[v] for f in FAMILIES] for v in V}, index=FAMILIES).to_csv(OUT / "tables" / "T1b_families_present.csv")   # tableau
common_fams = set.intersection(*fams.values())                       # familles présentes partout
if TASK == "binary" and "Benign" not in common_fams:                 # tâche binaire sans bénin
    raise ValueError("Binary task impossible: class Benign missing in " + ", ".join(v for v in V if "Benign" not in fams[v]))   # arrêt
if COMMON_SCOPE != "none":                                           # périmètre commun
    if any(fams[v] != common_fams for v in V):                       # familles différentes
        print(f"  -> families restricted to the {len(common_fams)} common ones")   # signalement
    FAMILIES = [f for f in FAMILIES if f in common_fams]             # familles communes
    DF_RAW = {v: d[d["family"].isin(FAMILIES)].reset_index(drop=True) for v, d in DF_RAW.items()}   # filtre
else:                                                                # pas de périmètre
    FAMILIES = [f for f in FAMILIES if any(f in fams[v] for v in V)]  # familles présentes quelque part
print("Families analysed:", FAMILIES)                              # contrôle
display(cov)                                                         # tableau de couverture

def make_target(df):                                                 # cible des modèles
    return (df["family"] != "Benign").astype(int) if TASK == "binary" else df["family"]   # binaire ou famille

dist = pd.concat(COUNTS, axis=1)                                     # comptes des versions côte à côte
dist.to_csv(OUT / "tables" / "T1_class_distribution.csv")          # tableau
show(dist.round(2))                                                        # affichage

# ## 4. Audit qualité
#
# Mesuré **avant** nettoyage, sur l'échantillon de travail, avec les mêmes règles pour toutes les versions :
#
# - doublons exacts (features identiques) et conflits d'étiquette (features identiques, familles différentes) ;
# - valeurs infinies et manquantes ;
# - colonnes de variance nulle.
#
# Ces chiffres justifient le nettoyage et alimentent la section « Datasets » de l'article.

# **Étape 4.1 — Auditer la qualité avant de nettoyer.**
# *Ce que fait la cellule :* pour chaque version, compte les doublons exacts, les conflits d'étiquette (mêmes features, familles différentes), les valeurs infinies ou manquantes et les colonnes constantes.
# *Pourquoi :* ces chiffres justifient le nettoyage et vont dans la section « Datasets » de l'article. Sur les vraies données : environ 20 % de doublons dans A2 (39 features), aucun dans A1 (46 features).
# *Sortie :* `T2_audit_qualite.csv`.

# ============================================================================
# Cellule 22
# ============================================================================
# 4.1 Audit
def feature_cols(v, df):                                             # features d'une version présentes dans le tableau
    return [c for c in FEATURES[v] if c in df.columns]               # liste détectée en 1.4

def audit(v, df):                                                    # indicateurs de qualité d'une version
    cols = feature_cols(v, df)                                       # features
    if not cols:                                                     # aucune feature retrouvée dans l'échantillon
        raise RuntimeError(f"[{v}] none of the {len(FEATURES[v])} features of 1.4 is in the sample "   # diagnostic
                           f"({list(df.columns)[:8]} ...). Run again from 1.4; if the error persists, empty {OUT / 'cache'}.")
    X = df[cols].apply(pd.to_numeric, errors="coerce")               # conversion numérique
    h = pd.util.hash_pandas_object(X, index=False)                   # empreinte de chaque ligne
    dup = h.duplicated(keep="first")                                 # lignes identiques à une précédente
    conflicts = df.assign(_h=h.values).groupby("_h")["family"].nunique()   # familles par groupe de lignes identiques
    in_conflict = h.isin(conflicts[conflicts > 1].index)             # lignes dont les features existent dans une autre famille
    return {                                                         # bilan
        "version": v,                                                # version
        "n_rows": len(df),                                           # nombre de lignes
        "features": len(cols),                                       # nombre de features
        "exact_duplicates_%": round(100 * dup.mean(), 2),             # part de doublons
        "conflicting_rows_%": round(100 * in_conflict.mean(), 2),   # mêmes features, familles différentes
        "inf_cells": int(np.isinf(X.to_numpy(dtype=float)).sum()),   # valeurs infinies
        "nan_cells": int(X.isna().sum().sum()),                   # valeurs manquantes
        "zero_variance_columns": int((X.replace([np.inf, -np.inf], np.nan).nunique() <= 1).sum()),   # colonnes constantes
        "source_files": df["source_file"].nunique(),              # nombre de fichiers d'origine
    }

audit_tbl = pd.DataFrame([audit(v, DF_RAW[v]) for v in V]).set_index("version")   # audit de toutes les versions
audit_tbl.to_csv(OUT / "tables" / "T2_quality_audit.csv")            # tableau pour l'article
show(audit_tbl.T)                                                          # affichage

# **Étape 4.2 — Vérifier que MERGED_CSV reproduit les CSV par capture.**
# *Ce que fait la cellule :* compare les colonnes de Merged01 à celles de A2 et cherche les lignes de l'échantillon A2 retrouvées à l'identique dans un extrait de Merged01.
# *Pourquoi :* c'est la justification chiffrée, à citer dans l'article, de ne pas traiter MERGED_CSV comme une version à part. Ignorée en mode démo.
# *Vérifié le 27 novembre 2026 sur les fichiers complets* (`verification_donnees/`) : mêmes 39 colonnes plus `Label` ; 45 019 243 lignes dans Merged contre 46 776 700 dans les CSV par capture. L'écart est presque uniforme (environ −4,3 % pour chaque attaque) et vient de 9 fichiers Merged tronqués dans l'archive publiée (Merged42, 44 et 46 à 52). MERGED_CSV n'apporte donc aucune ligne ni colonne nouvelle.

# ============================================================================
# Cellule 24
# ============================================================================
# 4.2 Vérification : MERGED_CSV reproduit-il les CSV par capture (A2) ?
# Justifie, chiffres à l'appui, de ne pas traiter MERGED_CSV comme une version à part. Lecture partielle, sans effet sur la suite.
MERGED_PATH = Path("data/raw/CICIoT2023")                             # dossier des fichiers Merged*.csv
MERGED_ROWS = 200_000                                                # lignes de Merged comparées
merged_files = sorted(MERGED_PATH.glob("Merged*.csv"))               # fichiers Merged
if DEMO or not merged_files:                                         # rien à vérifier en démo ou sans fichiers
    print("MERGED_CSV check skipped (demo or missing files).")   # signalement
else:                                                                # vraies données
    m = pd.read_csv(merged_files[0], nrows=MERGED_ROWS, low_memory=False)   # extrait de Merged01
    m.columns = m.columns.astype(str).str.strip()                    # noms nettoyés
    same_cols = [c for c in FEATURES["A2"] if c in m.columns]        # features communes
    print(f"Columns: Merged {m.shape[1]}; A2 {len(FEATURES['A2'])} features, {len(same_cols)} of them present in Merged; "
          f"missing from Merged: {sorted(set(FEATURES['A2']) - set(m.columns))}; extra in Merged: {sorted(c for c in set(m.columns) - set(FEATURES['A2']) if c.lower() != 'label')}")
    h = lambda d: pd.util.hash_pandas_object(d[same_cols].apply(pd.to_numeric, errors="coerce").round(6), index=False)   # empreinte des lignes
    hm, ha = set(h(m)), set(h(DF_RAW["A2"]))                         # empreintes Merged et échantillon A2
    share = 100 * len(ha & hm) / len(ha)                             # part des lignes de A2 retrouvées dans l'extrait de Merged
    print(f"{len(ha & hm):,} rows of the A2 sample ({share:.2f} %) appear identically in the first {len(m):,} rows of Merged01 "
          f"(one file out of {len(merged_files)}: only a small share is expected, but it must be non-zero if the source is the same).")
    print("Compare mainly columns and distributions; a non-zero overlap of exact rows confirms the same source.")

# **Étape 4.3 — Vérifier ce que mesurent IAT, Number et Weight.**
# *Ce que fait la cellule :* pour chaque version qui les contient, donne la plage de valeurs (1er centile, médiane, 99e centile) et la valeur la plus fréquente de ces trois colonnes, attaque par attaque ; compte les attaques dont la plage d'IAT ne recoupe celle d'aucune autre.
# *Pourquoi :* une colonne dont chaque attaque occupe une plage propre, ou qui prend une valeur fixe par catégorie d'attaque, ne décrit pas le trafic mais la façon dont le jeu a été produit (horodatage de la capture, taille de la fenêtre de calcul). C'est la preuve directe, au niveau des données, de ce que mesure l'ablation 13.2.
# *Vérifié le 27 novembre 2026 sur les fichiers complets* (`verification_donnees/`) : dans A1, l'IAT des attaques par inondation vaut environ 8,3 × 10⁷ avec une bande de valeurs propre à chaque attaque, et celui des autres classes vaut soit près de 0, soit environ 1,66 × 10⁸ ; dans A2, l'IAT est un temps inter-arrivées (médianes par attaque de 3 × 10⁻⁵ à 2,5 × 10⁻²). Dans A2, `Number` vaut 100 pour plus de 99 % des lignes DDoS, DoS et Mirai et 10 pour plus de 99 % des autres : c'est la taille de la fenêtre de paquets, choisie par catégorie d'attaque.
# *Sorties :* `T2b_nature_IAT_Number_Weight.csv`, `T2c_resume_nature_colonnes.csv`, figure C7.

# ============================================================================
# Cellule 26
# ============================================================================
# 4.3 Nature des colonnes IAT, Number et Weight : mesure du trafic ou trace du traitement ?
# Une feature de trafic a des plages de valeurs qui se recouvrent d'une attaque à l'autre. Une colonne dont chaque attaque
# occupe une plage propre (horodatage de la capture) ou qui prend une valeur fixe par catégorie (taille de la fenêtre
# de calcul) reflète la façon dont le jeu a été produit : un modèle peut alors reconnaître la capture, pas l'attaque.
BIG_IAT = 1e6                                                        # au-delà, une valeur d'IAT n'est pas un temps entre deux paquets

def suspect_series(v, s):                                            # valeurs numériques d'une colonne soupçonnée, ou None si absente
    low = {c.lower(): c for c in DF_RAW[v].columns}                  # recherche insensible à la casse
    return pd.to_numeric(DF_RAW[v][low[s.lower()]], errors="coerce") if s.lower() in low else None   # colonne en numérique

nat_rows = []                                                        # une ligne par (version, colonne, attaque)
for v in V:                                                          # pour chaque version
    for s in SUSPECT_FEATURES:                                       # IAT, Number, Weight
        x = suspect_series(v, s)                                     # valeurs
        if x is None: continue                                       # colonne absente de cette version
        for lbl, g in x.groupby(DF_RAW[v]["orig_label"]):            # par attaque (étiquette fine)
            g = g.dropna()                                           # valeurs présentes
            if not len(g): continue                                  # attaque sans valeur
            vc = g.round(3).value_counts()                           # valeurs les plus fréquentes
            nat_rows.append(dict(version=v, feature=s, attack=lbl, family=family_of(lbl), n_rows=len(g),   # identifiants
                                 p01=g.quantile(0.01), q25=g.quantile(0.25), median_value=g.median(), q75=g.quantile(0.75), p99=g.quantile(0.99),   # plage
                                 share_above_1e6_pct=100 * (g > BIG_IAT).mean(),                                # grandes valeurs
                                 dominant_value=vc.index[0], dominant_share=vc.iloc[0] / len(g)))          # valeur fixe ?
nature = pd.DataFrame(nat_rows)                                      # tableau détaillé
nature.to_csv(OUT / "tables" / "T2b_IAT_Number_Weight_nature.csv", index=False)   # pour l'article

def iat_bands(v):                                                    # plages d'IAT par attaque dans la grappe principale des grandes valeurs
    x = suspect_series(v, "IAT")                                     # valeurs d'IAT
    if x is None or (x > BIG_IAT).mean() < 0.05:                     # pas d'IAT, ou presque aucune grande valeur
        return None                                                  # IAT se comporte comme un temps inter-arrivées
    centre = x[x > BIG_IAT].median()                                 # centre de la grappe principale
    m = (x > 0.9 * centre) & (x < 1.1 * centre)                      # lignes de cette grappe
    g = x[m].groupby(DF_RAW[v].loc[m, "orig_label"])                 # par attaque
    t = pd.DataFrame({"n_rows": g.size(), "q25": g.quantile(0.25), "q75": g.quantile(0.75)})   # plage interquartile de chaque attaque
    t = t[t["n_rows"] >= 50].sort_values("q25")                      # attaques assez représentées, dans l'ordre des valeurs
    iv = t[["q25", "q75"]].to_numpy()                                # plages
    t["distinct_range"] = [not any(i != j and iv[i, 0] <= iv[j, 1] and iv[j, 0] <= iv[i, 1] for j in range(len(iv))) for i in range(len(iv))]   # sans recouvrement
    return t                                                         # une ligne par attaque

BANDS = {v: iat_bands(v) for v in V}                                 # None si IAT est absent ou se comporte comme un temps inter-arrivées
nat_sum = []                                                         # résumé par version et colonne
for (v, s), t in nature.groupby(["version", "feature"]):             # pour chaque colonne de chaque version
    r = dict(version=v, feature=s, n_attacks=len(t), median_min=t["median_value"].min(), median_max=t["median_value"].max(),   # étendue des médianes
             rows_above_1e6_pct=float(np.average(t["share_above_1e6_pct"], weights=t["n_rows"])))                        # part de grandes valeurs
    if s == "IAT":                                                   # IAT : plages propres à chaque attaque ?
        b = BANDS[v]                                                 # plages dans la grappe des grandes valeurs
        r.update(attacks_in_cluster=len(b) if b is not None else 0, attacks_distinct_range=int(b["distinct_range"].sum()) if b is not None else 0)
    else:                                                            # Number, Weight : valeur fixe par catégorie ?
        r.update(dominant_values=", ".join(f"{u:g}" for u in sorted(t["dominant_value"].unique())[:6]),   # valeurs les plus fréquentes
                 dominant_share_median=t["dominant_share"].median())                                         # proche de 1 = constante par attaque
    nat_sum.append(r)                                                # ajout
nat_sum = pd.DataFrame(nat_sum)                                      # tableau résumé
nat_sum.to_csv(OUT / "tables" / "T2c_column_nature_summary.csv", index=False)   # pour l'article
display(nat_sum.round(3))                                            # affichage
fixed = nature[nature.feature != "IAT"]                              # Number et Weight
if len(fixed):                                                       # valeurs dominantes par famille : une valeur par catégorie = taille de fenêtre
    display(fixed.groupby(["version", "feature", "family"])["dominant_value"]
            .agg(lambda u: ", ".join(f"{w:g}" for w in sorted(set(u)))).unstack(["version", "feature"]))
for v, b in BANDS.items():                                           # lecture d'IAT, version par version
    x = suspect_series(v, "IAT")                                     # valeurs d'IAT
    if x is None: continue                                           # version sans IAT
    if b is None:                                                    # comportement normal
        print(f"{v}: IAT behaves like an inter-arrival time (median {x.median():.2g}, {100 * (x > BIG_IAT).mean():.2f} % of values above 1e6).")
    else:                                                            # grandes valeurs en bandes
        print(f"{v}: {100 * (x > BIG_IAT).mean():.0f} % of IAT values exceed 1e6; in the main cluster ({b['q25'].min():.4g} to {b['q75'].max():.4g}), "
              f"{int(b['distinct_range'].sum())} attacks out of {len(b)} have an interquartile range overlapping no other (figure C7).")

iat_versions = [v for v in V if suspect_series(v, "IAT") is not None]   # versions qui ont une colonne IAT
if HAS_MPL and iat_versions:                                         # figure C7 : IAT par attaque
    import matplotlib.pyplot as plt                                  # tracé
    order = nature[(nature.feature == "IAT") & (nature.version == iat_versions[0])].sort_values(["median_value", "q75"])["attack"].tolist()   # ordre de lecture
    order += sorted(set(nature[nature.feature == "IAT"]["attack"]) - set(order))   # attaques absentes de la première version
    panels = [(v, kind) for v in iat_versions for kind in ("all", "zoom") if kind == "all" or BANDS[v] is not None]   # un panneau par version, suivi de son zoom
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 0.3 * len(order) + 1.8), sharey=True)   # panneaux côte à côte
    rng_fig = np.random.default_rng(GLOBAL_SEED)                     # tirage reproductible des points affichés
    for ax, (v, kind) in zip(np.atleast_1d(axes), panels):           # pour chaque panneau
        x, lab = suspect_series(v, "IAT"), DF_RAW[v]["orig_label"]   # valeurs et attaques
        for k, a in enumerate(order):                                # une ligne de points par attaque
            xa = x[(lab == a).to_numpy()].dropna().to_numpy()        # valeurs de l'attaque
            if kind == "zoom":                                       # zoom : grappe principale seulement
                b = BANDS[v]; xa = xa[(xa >= b["q25"].min() * 0.999) & (xa <= b["q75"].max() * 1.001)]   # valeurs de la grappe
            if not len(xa): continue                                 # rien à tracer
            xa = rng_fig.choice(xa, size=min(400, len(xa)), replace=False)   # au plus 400 points par attaque
            ax.scatter(xa, k + rng_fig.uniform(-0.3, 0.3, len(xa)), s=2, alpha=0.35, color="#4c72b0", rasterized=True)   # nuage
        if kind == "all":                                           # vue d'ensemble, échelle log
            ax.set_xscale("symlog", linthresh=1e-6); ax.set_xticks([0, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6, 1e8])   # axe log, graduations espacées
            ax.set_title(f"{v}: IAT per attack (log scale)", fontsize=9)   # titre
        else:                                                        # zoom linéaire : une bande par attaque
            ax.set_title(f"{v}: zoom on large values (linear scale)", fontsize=9)   # titre
        ax.set_xlabel("IAT")                                         # axe horizontal
    np.atleast_1d(axes)[0].set_yticks(range(len(order)), order, fontsize=7)   # attaques en ordonnée
    fig.tight_layout()                                               # mise en page
    for ext_ in ("png", "pdf"):                                      # deux formats (la fonction save() n'est définie qu'en 6.1)
        fig.savefig(OUT / "figures" / f"figC7_IAT_by_attack.{ext_}", bbox_inches="tight", dpi=300)   # enregistrement
    plt.close("all")                                                       # affichage
print("Reading: IAT values of 1e7 or more, arranged in bands specific to each attack, are not inter-arrival times; "
      "a Number value fixed per attack category is the size of the computation window. See ablation 13.2.")

# **Étape 4.4 — Lire IAT comme une date de capture (ajout du 19 décembre 2026).**
# *Ce que fait la cellule :* relit, dans tous les fichiers de la version où IAT prend de grandes valeurs (A1), les colonnes IAT, Number et Weight de chaque ligne ; cherche le multiplicateur k tel que IAT × k soit une date Unix proche des captures ; compare cette date, attaque par attaque, aux périodes d'activité des captures d'une version qui garde un horodatage (B) ; choisit le fuseau horaire de cet horodatage parmi plusieurs candidats, sur les données.
# *Pourquoi :* si IAT × k retombe, à quelques minutes près, dans les périodes où la même attaque a été capturée, la colonne ne mesure pas un temps entre paquets : elle contient la date de la capture, donc l'étiquette. Le calcul est fait sur toutes les lignes lues, pas sur des quantiles.
# *Sorties :* `T2d_IAT_capture_date_by_attack.csv`, `T2e_IAT_time_zone_check.csv`, `T2f_capture_activity_periods_<version>.csv`, `T2g_IAT_dated_by_Number.csv`, figure C8.

# ============================================================================
# Cellule 26b (ajout du 19 décembre 2026)
# ============================================================================
# 4.4 IAT lue comme une date : comparaison avec l'horodatage des captures d'une autre version
IAT_FACTORS = [1, 2, 4, 5, 8, 10, 16, 20, 25, 32, 40, 50, 64, 100]   # multiplicateurs essayés : IAT × k est-il une date Unix ?
IAT_GAP_MIN = 30                                                     # minutes sans aucune ligne : au-delà, une capture compte deux périodes d'activité
IAT_TOL_MIN = 5                                                      # tolérance, en minutes, pour dire qu'une date tombe dans une période d'activité
IAT_MARGIN_DAYS = 120                                                # une date est acceptée jusqu'à 120 jours avant la première capture ou après la dernière
IAT_ZONES = ["America/Moncton", "America/Halifax", "America/St_Johns", "America/Toronto", "America/Winnipeg",   # fuseaux candidats (le CIC est au Nouveau-Brunswick),
             "America/Edmonton", "America/Vancouver", "UTC", "Europe/London", "Europe/Paris",                    # suivis de fuseaux témoins
             "Asia/Kolkata", "Asia/Shanghai", "Asia/Tokyo", "Australia/Sydney"]
IAT_OFFSETS = [float(h) for h in range(-12, 15)]                     # décalages fixes candidats (heure locale = UTC + décalage)
TS_FORMATS = ["%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S",   # formats d'horodatage essayés, jour en premier d'abord
              "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S.%f"]
EPOCH0 = pd.Timestamp("1970-01-01")                                  # origine des dates Unix

def date_columns(v):                                                 # colonnes d'horodatage d'une version (texte reconnu comme date en 1.4)
    t = SCHEMA[v]                                                    # schéma de la version
    return [c for c in t.index if t.loc[c, "text_kind"] == "date"]  # noms des colonnes

def ts_format(v, col):                                               # format qui lit le plus d'horodatages, sur un extrait de chaque fichier
    vals = pd.concat([read_head(f, 200)[col].astype(str).str.strip() for f in FILES[v]], ignore_index=True)   # 200 valeurs par fichier
    best, share = None, 0.0                                          # meilleur format et part de valeurs lues
    for fmt in TS_FORMATS:                                           # essai de chaque format, dans l'ordre
        ok = float(pd.to_datetime(vals, format=fmt, errors="coerce").notna().mean())   # part de valeurs lues
        if ok > share + 1e-9:                                        # strictement mieux : à égalité, le premier format gagne
            best, share = fmt, ok
    return best, share                                               # format retenu

def capture_minutes(v, col, fmt):                                    # minutes d'activité de chaque capture (heure du fichier) et nombre de lignes par minute
    cache = OUT / "cache" / f"{v}_capture_minutes_{fingerprint(FILES[v], [col, fmt])}.csv"   # cache lié aux fichiers et au format
    if cache.exists():                                               # déjà calculé
        return pd.read_csv(cache, parse_dates=["minute"])            # relecture
    parts = []                                                       # un tableau par fichier
    for f in FILES[v]:                                               # pour chaque capture
        cnt = None                                                   # lignes par minute
        for c in pd.read_csv(f, usecols=lambda n: str(n).strip() == col, chunksize=CHUNK, low_memory=False):   # seule colonne d'horodatage
            m = pd.to_datetime(c.iloc[:, 0].astype(str).str.strip(), format=fmt, errors="coerce").dt.floor("min")   # minute de chaque ligne
            vc = m.value_counts()                                    # lignes par minute dans ce morceau (les valeurs illisibles sont ignorées)
            cnt = vc if cnt is None else cnt.add(vc, fill_value=0)   # cumul
        if cnt is None or not len(cnt):                              # fichier sans ligne lisible
            continue
        cnt = cnt.sort_index()                                       # ordre chronologique
        parts.append(pd.DataFrame({"capture": capture_stem(f), "attack": file_label(v, f) or label_from_filename(f),   # capture et attaque
                                   "minute": cnt.index, "n_rows": cnt.to_numpy().astype(int)}))
    out = pd.concat(parts, ignore_index=True)                        # toutes les captures
    out.to_csv(cache, index=False)                                   # mise en cache
    return pd.read_csv(cache, parse_dates=["minute"])                # relu du cache : mêmes types à chaque exécution

def capture_segments(minutes):                                       # périodes d'activité : minutes qui se suivent, coupées par un silence de plus de IAT_GAP_MIN
    rows = []                                                        # une ligne par période
    for cap, g in minutes.groupby("capture", sort=False):            # pour chaque capture
        g = g.sort_values("minute")                                  # ordre chronologique
        cut = g["minute"].diff().gt(pd.Timedelta(minutes=IAT_GAP_MIN)).cumsum()   # numéro de période
        for k, s in g.groupby(cut):                                  # pour chaque période
            rows.append(dict(capture=cap, attack=s["attack"].iloc[0], period=int(k) + 1, start_local=s["minute"].iloc[0],
                             end_local=s["minute"].iloc[-1] + pd.Timedelta(minutes=1), n_rows=int(s["n_rows"].sum())))
    return pd.DataFrame(rows)                                        # tableau des périodes

def to_utc_epoch(local, zone):                                       # heure locale naïve -> secondes Unix (UTC), pour un fuseau nommé ou un décalage fixe
    local = pd.Series(pd.to_datetime(local)).reset_index(drop=True)  # série de dates
    if not isinstance(zone, str):                                    # décalage fixe en heures : locale = UTC + décalage
        return (local - EPOCH0).dt.total_seconds().to_numpy() - 3600.0 * zone
    loc = local.dt.tz_localize(zone, ambiguous=np.zeros(len(local), dtype=bool), nonexistent="shift_forward")   # heure d'été gérée par le fuseau
    return (loc.dt.tz_convert("UTC").dt.tz_localize(None) - EPOCH0).dt.total_seconds().to_numpy()

def merged_intervals(seg, zone):                                     # attaque (nom canonique) -> débuts et fins des périodes, en secondes UTC, triés et fusionnés
    s, e = to_utc_epoch(seg["start_local"], zone), to_utc_epoch(seg["end_local"], zone)   # bornes en UTC
    out = {}                                                         # résultat
    for a, idx in seg.groupby(seg["attack"].map(canon_label).to_numpy()).indices.items():   # pour chaque attaque
        o = np.argsort(s[idx]); ss, ee = s[idx][o], e[idx][o]        # périodes triées par début
        S, E = [ss[0]], [ee[0]]                                      # fusion des périodes qui se recouvrent
        for x, y in zip(ss[1:], ee[1:]):
            if x <= E[-1]: E[-1] = max(E[-1], y)
            else: S.append(x); E.append(y)
        out[a] = (np.array(S), np.array(E))
    return out

def inside_periods(t, S, E, tol):                                    # la date t (secondes UTC) tombe-t-elle dans une période [S, E], à tol secondes près ?
    i = np.searchsorted(S - tol, t, side="right") - 1                # dernière période commencée avant t
    return (i >= 0) & (t <= E[np.clip(i, 0, len(E) - 1)] + tol)

def decode_iat(x, lo, hi):                                           # pour chaque valeur d'IAT : multiplicateur k tel que lo <= IAT × k <= hi (0 si aucun), et date obtenue
    x = np.asarray(x, dtype=float)                                   # valeurs
    k_row = np.zeros(len(x), dtype=np.int16)                         # multiplicateur retenu par ligne
    for k in IAT_FACTORS:                                            # au plus un k convient : la fenêtre [lo, hi] est bien plus étroite que l'écart entre deux k
        with np.errstate(invalid="ignore"):
            m = (k_row == 0) & (x * k >= lo) & (x * k <= hi)
        k_row[m] = k
    return k_row, np.where(k_row > 0, x * k_row, np.nan)             # k et date Unix (NaN si la valeur ne se lit pas comme une date)

def iat_columns(v):                                                  # passe complète sur les fichiers d'une version : attaque, IAT, Number, Weight de chaque ligne
    ext = ".parquet" if HAS_PARQUET else ".pkl"                      # format du cache
    cache = OUT / "cache" / f"{v}_iat_columns_{fingerprint(USED[v], SUSPECT_FEATURES)}{ext}"   # cache lié aux fichiers
    if cache.exists():                                               # déjà lu
        return pd.read_parquet(cache) if HAS_PARQUET else pd.read_pickle(cache)
    low = {s.lower() for s in SUSPECT_FEATURES}                      # colonnes voulues, sans tenir compte de la casse
    parts = []                                                       # morceaux lus
    for f in USED[v]:                                                # pour chaque fichier
        fl = file_label(v, f)                                        # étiquette du fichier (ou None : colonne étiquette)
        for c in pd.read_csv(f, usecols=lambda n: str(n).strip().lower() in low or str(n).strip() == LABEL_COL[v], chunksize=CHUNK, low_memory=False):
            c.columns = c.columns.astype(str).str.strip()            # noms nettoyés
            d = pd.DataFrame({"attack": (c[LABEL_COL[v]].astype(str) if fl is None else pd.Series(fl, index=c.index)).to_numpy()})   # attaque de chaque ligne
            for s in SUSPECT_FEATURES:                               # IAT, Number, Weight
                col = next((k for k in c.columns if k.lower() == s.lower()), None)   # nom réel de la colonne
                if col is not None:
                    d[s] = pd.to_numeric(c[col], errors="coerce").to_numpy()
            parts.append(d)
    out = pd.concat(parts, ignore_index=True)                        # toutes les lignes
    out["attack"] = out["attack"].astype(str)                        # étiquette en texte
    out.to_parquet(cache, index=False) if HAS_PARQUET else out.to_pickle(cache)   # mise en cache
    return out

def fmt_utc(sec):                                                    # secondes Unix -> texte « AAAA-MM-JJ HH:MM » (UTC)
    return "" if sec is None or not np.isfinite(sec) else pd.Timestamp(float(sec), unit="s").strftime("%Y-%m-%d %H:%M")

IAT_SRC = [v for v in V if BANDS.get(v) is not None]                 # versions dont l'IAT prend de grandes valeurs (4.3)
TS_REF = [v for v in CAP_VERSIONS if v not in IAT_SRC and date_columns(v)]   # versions découpées par capture qui gardent un horodatage
IAT_AUDIT, IAT_INFO = {}, {}                                         # résumé (repris en 16) et, par version, date de chaque ligne de l'échantillon de travail
_fmt = ts_format(TS_REF[0], date_columns(TS_REF[0])[0]) if TS_REF else (None, 0.0)   # format des horodatages de la version de référence
if not IAT_SRC or not TS_REF or _fmt[0] is None or _fmt[1] < 0.9:    # analyse sans objet
    print("4.4 skipped: it needs a version whose IAT takes large values and a per-capture version with a readable timestamp column.")
else:
    ref, ts_col = TS_REF[0], date_columns(TS_REF[0])[0]              # version de référence et sa colonne d'horodatage
    print(f"4.4 Reference: {ref}, column '{ts_col}', format '{_fmt[0]}' ({100 * _fmt[1]:.1f} % of values read)")
    seg = capture_segments(capture_minutes(ref, ts_col, _fmt[0]))    # périodes d'activité de chaque capture, en heure du fichier
    lo = (seg["start_local"].min() - EPOCH0).total_seconds() - 86400.0 * IAT_MARGIN_DAYS   # fenêtre des dates acceptées (secondes Unix) ;
    hi = (seg["end_local"].max() - EPOCH0).total_seconds() + 86400.0 * IAT_MARGIN_DAYS     # la marge couvre largement l'incertitude sur le fuseau
    caps_ref = {a: {_key(c) for c in u} for a, u in seg.groupby(seg["attack"].map(canon_label).to_numpy())["capture"].agg(set).items()}   # captures de chaque attaque dans la référence
    caps_oth = {}                                                    # captures de chaque attaque dans les autres versions découpées par capture (A2)
    for w in CAP_VERSIONS:
        for f in (FILES[w] if w != ref else []):
            caps_oth.setdefault(canon_label(label_from_filename(f)), set()).add(capture_key(f))
    complete = {a for a in caps_ref if caps_oth.get(a) and caps_oth[a] <= caps_ref[a]}   # attaques dont la référence contient toutes les captures connues ailleurs
    zones = {z: z for z in IAT_ZONES} | {f"UTC{h:+.0f}h": h for h in IAT_OFFSETS}          # candidats : fuseaux nommés, puis décalages fixes
    t2d, t2g, tz_all = [], [], []                                    # tableaux
    for v in IAT_SRC:                                                # pour chaque version à grandes valeurs d'IAT
        d = iat_columns(v)                                           # attaque, IAT, Number, Weight de toutes les lignes lues
        x = d["IAT"].to_numpy(dtype=float)                           # IAT
        k_row, t = decode_iat(x, lo, hi)                             # multiplicateur et date de chaque ligne
        dated = k_row > 0                                            # lignes dont l'IAT se lit comme une date
        lab44 = {canon_label(a): a for a in sorted(d["attack"].unique(), reverse=True)}   # nom canonique -> nom lisible
        canon = d["attack"].map({a: canon_label(a) for a in d["attack"].unique()}).to_numpy()   # attaque canonique de chaque ligne
        # 1) Fuseau horaire de la référence : celui qui place le plus de dates dans les périodes d'activité de la même attaque
        pool = np.flatnonzero(dated & np.isin(canon, sorted(complete)))   # attaques entièrement présentes dans la référence...
        if len(pool) < 1000:                                         # ...sinon toutes celles que la référence contient
            pool = np.flatnonzero(dated & np.isin(canon, sorted(caps_ref)))
        if len(pool) > 300_000:                                      # sous-échantillon pour comparer les candidats
            pool = np.sort(np.random.default_rng(GLOBAL_SEED).choice(pool, 300_000, replace=False))
        tz_rows = []                                                 # score de chaque candidat
        for label, z in zones.items():
            try:
                iv = merged_intervals(seg, z)                        # périodes en UTC selon ce candidat
            except Exception as e_:                                  # fuseau inconnu du système
                continue
            ok = np.zeros(len(pool), dtype=bool)                     # dates qui tombent dans une période
            for a, (S, E) in iv.items():
                m = canon[pool] == a
                if m.any(): ok[m] = inside_periods(t[pool][m], S, E, 60.0 * IAT_TOL_MIN)
            tz_rows.append(dict(version=v, reference=ref, candidate=label, kind="named zone" if isinstance(z, str) else "fixed offset",
                                rows_compared=len(pool), inside_pct=100 * ok.mean() if len(pool) else np.nan))
        tz = pd.DataFrame(tz_rows).sort_values("inside_pct", ascending=False, kind="stable").reset_index(drop=True)   # à égalité : fuseaux nommés d'abord
        tz_all.append(tz)
        if not len(tz) or not np.isfinite(tz["inside_pct"].iloc[0]) or tz["inside_pct"].iloc[0] <= 0:   # aucune date ne tombe dans une capture
            print(f"{v}: IAT × k gives a date for {100 * dated.mean():.1f} % of rows, but none falls within a capture period of {ref}: no comparison.")
            continue
        zone_label = tz["candidate"].iloc[0]; zone = zones[zone_label]   # fuseau retenu
        iv = merged_intervals(seg, zone)                             # périodes d'activité en UTC
        ins = np.zeros(len(d), dtype=bool); ins0 = np.zeros(len(d), dtype=bool)   # date dans une période (avec tolérance, sans tolérance)
        for a, (S, E) in iv.items():
            m = dated & (canon == a)
            if m.any():
                ins[m] = inside_periods(t[m], S, E, 60.0 * IAT_TOL_MIN); ins0[m] = inside_periods(t[m], S, E, 0.0)
        # 2) Même lecture sur l'échantillon de travail (les lignes qui servent aux modèles)
        xs = suspect_series(v, "IAT").to_numpy(dtype=float)          # IAT de l'échantillon
        ks, ts_ = decode_iat(xs, lo, hi)                             # multiplicateur et date
        cs = DF_RAW[v]["orig_label"].map(canon_label).to_numpy()     # attaque canonique
        ins_s = np.zeros(len(xs), dtype=bool)                        # date dans une période de la référence
        for a, (S, E) in iv.items():
            m = (ks > 0) & (cs == a)
            if m.any(): ins_s[m] = inside_periods(ts_[m], S, E, 60.0 * IAT_TOL_MIN)
        IAT_INFO[v] = pd.DataFrame({"factor": ks, "date_utc_s": ts_, "in_reference_period": ins_s}, index=DF_RAW[v].index)   # aligné sur DF_RAW[v]
        # 3) Tableau par attaque
        for a in sorted(lab44, key=lambda u: lab44[u].lower()):      # pour chaque attaque de la version
            m = canon == a; md = m & dated; n = int(m.sum())         # lignes de l'attaque, lignes datées
            kk = pd.Series(k_row[md]).value_counts()                 # multiplicateurs rencontrés
            q = np.nanquantile(t[md], [0, 0.01, 0.5, 0.99, 1]) if md.any() else [np.nan] * 5   # plage des dates
            S, E = iv.get(a, (np.array([]), np.array([])))           # périodes de la référence pour cette attaque
            mi = md & ins                                            # lignes datées qui tombent dans une période
            ms = cs == a                                             # lignes de l'échantillon de travail
            oth = np.zeros(int(md.sum()), dtype=bool)                # dates qui tombent dans une période de capture d'une autre attaque
            for b_, (Sb, Eb) in iv.items():
                if b_ != a and md.any(): oth |= inside_periods(t[md], Sb, Eb, 60.0 * IAT_TOL_MIN)
            t2d.append(dict(
                version=v, attack=lab44[a], family=family_of(lab44[a]), in_common_scope=bool(KEEP is None or a in KEEP), n_rows=n,
                large_iat_pct=100 * float((x[m] > BIG_IAT).mean()), dated_pct=100 * md.sum() / n,
                factor=int(kk.index[0]) if len(kk) else 0, factor_share_pct=100 * kk.iloc[0] / kk.sum() if len(kk) else np.nan,
                other_factors=", ".join(f"{int(k)} ({100 * c / kk.sum():.2f} %)" for k, c in kk.iloc[1:4].items()),
                date_min_utc=fmt_utc(q[0]), date_p01_utc=fmt_utc(q[1]), date_median_utc=fmt_utc(q[2]), date_p99_utc=fmt_utc(q[3]), date_max_utc=fmt_utc(q[4]),
                reference=ref, captures_in_reference=len(caps_ref.get(a, ())), captures_in_other_version=len(caps_oth.get(a, ())),
                captures_shared=len(caps_ref.get(a, set()) & caps_oth.get(a, set())),
                reference_complete=bool(a in complete), reference_first_start_utc=fmt_utc(S[0]) if len(S) else "", reference_last_end_utc=fmt_utc(E[-1]) if len(E) else "",
                reference_active_hours=float((E - S).sum() / 3600) if len(S) else np.nan,
                dated_in_reference_periods_pct=100 * mi.sum() / md.sum() if len(S) and md.any() else np.nan,
                dated_in_reference_periods_exact_pct=100 * (md & ins0).sum() / md.sum() if len(S) and md.any() else np.nan,
                dated_in_other_attack_periods_pct=100 * float(oth.mean()) if md.any() else np.nan,
                first_row_after_first_start_min=(np.nanmin(t[mi]) - S[0]) / 60 if mi.any() else np.nan,
                last_row_before_last_end_min=(E[-1] - np.nanmax(t[mi])) / 60 if mi.any() else np.nan,
                sample_rows=int(ms.sum()), sample_dated_pct=100 * float((ks[ms] > 0).mean()) if ms.any() else np.nan,
                sample_dated_in_reference_periods_pct=100 * ins_s[ms].sum() / max(1, int((ks[ms] > 0).sum())) if ms.any() and len(S) else np.nan))
        # 4) Lien entre la date et la colonne Number (taille de la fenêtre de calcul)
        if "Number" in d.columns:
            g = pd.DataFrame({"attack": d["attack"].to_numpy(), "Number": d["Number"].round(2).to_numpy(), "dated": dated, "factor": k_row})
            g = g.groupby(["attack", "Number"]).agg(n_rows=("dated", "size"), dated_pct=("dated", lambda u: 100 * u.mean()), factor=("factor", "max")).reset_index()
            g["share_of_attack_pct"] = 100 * g["n_rows"] / g.groupby("attack")["n_rows"].transform("sum")
            t2g.append(g[g["share_of_attack_pct"] >= 1].assign(version=v))
        # 5) Bilan et figure
        tab = pd.DataFrame([r for r in t2d if r["version"] == v])   # lignes de cette version
        sc = tab[tab["in_common_scope"] & (tab["captures_in_reference"] > 0)]   # attaques du périmètre présentes dans la référence
        full, part = sc[sc["reference_complete"]], sc[~sc["reference_complete"]]   # captures toutes présentes, ou en partie
        wavg = lambda u, col: float(np.average(u[col].fillna(0), weights=u["n_rows"] * u["dated_pct"])) if len(u) and (u["n_rows"] * u["dated_pct"]).sum() > 0 else np.nan
        kk_all = pd.Series(k_row[dated]).value_counts(normalize=True)
        tz2 = tz[tz["inside_pct"] < tz["inside_pct"].iloc[0] - 1e-9]  # premier candidat qui donne un autre résultat (les fuseaux équivalents sont à égalité)
        IAT_AUDIT[v] = dict(reference=ref, zone=zone_label, rows=len(d), dated_pct=100 * float(dated.mean()),
                            factors={int(k): round(100 * float(s), 3) for k, s in kk_all.items()},
                            zone_inside_pct=float(tz["inside_pct"].iloc[0]),
                            runner_up=str(tz2["candidate"].iloc[0]) if len(tz2) else "", runner_up_inside_pct=float(tz2["inside_pct"].iloc[0]) if len(tz2) else np.nan,
                            n_complete=len(full), complete_inside_pct=wavg(full, "dated_in_reference_periods_pct"),
                            complete_other_pct=wavg(full, "dated_in_other_attack_periods_pct"),
                            n_partial=len(part), partial_inside_pct=wavg(part, "dated_in_reference_periods_pct"))
        r_ = IAT_AUDIT[v]
        print(f"{v}: {len(d):,} rows read; IAT × k is a date within {IAT_MARGIN_DAYS} days of the {ref} captures for {r_['dated_pct']:.2f} % of them "
              f"(k: {', '.join(f'{k} for {s:.2f} %' for k, s in r_['factors'].items())}).")
        print(f"{v}: time zone of {ref} retained: {zone_label} ({r_['zone_inside_pct']:.2f} % of dates inside a capture period of the same attack; "
              f"best candidate with a different result, {r_['runner_up']}: {r_['runner_up_inside_pct']:.2f} %).")
        if r_["n_complete"]:                                         # attaques dont toutes les captures sont dans la référence
            print(f"{v}: {r_['n_complete']} attack(s) of the common scope whose captures are all in {ref}: {r_['complete_inside_pct']:.2f} % of dated rows "
                  f"fall within a capture period of the same attack (tolerance {IAT_TOL_MIN} min), and {r_['complete_other_pct']:.2f} % within a capture period of another attack.")
        if r_["n_partial"]:                                          # attaques dont une partie des captures manque dans la référence
            print(f"{v}: {r_['n_partial']} attack(s) with only part of their captures in {ref}: {r_['partial_inside_pct']:.2f} %; "
                  f"the other rows come from captures absent from {ref}.")
        if HAS_MPL and len(sc):                                      # figure C8 : dates tirées d'IAT et périodes d'activité des captures
            import matplotlib.pyplot as plt                          # tracé
            order44 = sc.sort_values("reference_first_start_utc")["attack"].tolist()   # attaques dans l'ordre des captures
            ncol = 4; nrow = int(np.ceil(len(order44) / ncol))       # grille
            fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 2.3 * nrow), squeeze=False)   # un panneau par attaque
            for ax, name in zip(axes.ravel(), order44):
                a = canon_label(name); S, E = iv[a]                  # périodes de la référence
                ta = t[dated & (canon == a)]                         # dates des lignes de l'attaque
                q0, q1 = (np.nanquantile(ta, [0.005, 0.995]) if len(ta) else (S[0], E[-1]))   # plage affichée : 99 % des dates...
                x0, x1 = min(S[0], q0), max(E[-1], q1)               # ...et toutes les périodes de la référence
                pad = 0.03 * (x1 - x0) + 60                          # marge
                hrs = lambda u: (np.asarray(u, dtype=float) - S[0]) / 3600   # heures depuis le début de la première capture
                for s_, e_ in zip(S, E):
                    ax.axvspan(hrs(s_), hrs(e_), color="#55a868", alpha=0.30, lw=0)   # périodes d'activité de la référence
                ax.plot(hrs((S + E) / 2), np.ones(len(S)), marker="v", ms=4, ls="none", color="#2e7d32",   # repère en haut de chaque période (visible même si elle est très courte)
                        transform=ax.get_xaxis_transform(), clip_on=False)
                ax.hist(hrs(ta[(ta >= x0 - pad) & (ta <= x1 + pad)]), bins=90, color="#4c72b0")   # dates tirées d'IAT
                ax.set_xlim(hrs(x0 - pad), hrs(x1 + pad)); ax.set_yticks([]); ax.tick_params(labelsize=7)
                r44 = sc.set_index("attack").loc[name]               # ligne du tableau pour cette attaque
                ax.set_title(f"{name} ({int(r44['captures_shared'])} of {int(r44['captures_in_other_version'])} captures in {ref}): "
                             f"{r44['dated_in_reference_periods_pct']:.1f} % inside", fontsize=8, pad=7)
            for ax in axes.ravel()[len(order44):]: ax.axis("off")    # panneaux vides
            fig.supxlabel(f"Hours since the start of the first {ref} capture of the attack ({ref} timestamps read as {zone_label} time). "
                          f"Blue: {v} rows, date = IAT × k. Green bands and marks: activity periods of the {ref} captures of the same attack.", fontsize=9)
            fig.tight_layout()                                       # mise en page
            for ext_ in ("png", "pdf"):                              # deux formats
                fig.savefig(OUT / "figures" / f"figC8_IAT_date_vs_capture_{v}.{ext_}", bbox_inches="tight", dpi=300)
            plt.close("all")
    if tz_all:                                                       # tableaux
        pd.concat(tz_all, ignore_index=True).to_csv(OUT / "tables" / "T2e_IAT_time_zone_check.csv", index=False)
    if t2d:
        t2d = pd.DataFrame(t2d)
        t2d.to_csv(OUT / "tables" / "T2d_IAT_capture_date_by_attack.csv", index=False)
        show(t2d[t2d["in_common_scope"]][["version", "attack", "n_rows", "dated_pct", "factor", "date_p01_utc", "date_p99_utc", "captures_in_reference",
                                          "captures_in_other_version", "captures_shared", "reference_first_start_utc", "reference_last_end_utc",
                                          "dated_in_reference_periods_pct", "dated_in_other_attack_periods_pct"]].round(2))
    if t2g:
        pd.concat(t2g, ignore_index=True).round(3).to_csv(OUT / "tables" / "T2g_IAT_dated_by_Number.csv", index=False)
    if IAT_AUDIT:                                                    # périodes d'activité, avec les bornes en UTC du fuseau retenu
        z_ = zones[next(iter(IAT_AUDIT.values()))["zone"]]
        seg.assign(start_utc=[fmt_utc(u) for u in to_utc_epoch(seg["start_local"], z_)], end_utc=[fmt_utc(u) for u in to_utc_epoch(seg["end_local"], z_)]) \
           .to_csv(OUT / "tables" / f"T2f_capture_activity_periods_{ref}.csv", index=False)
        print("Reading: when IAT × k falls within the periods in which the same attack was captured, the column holds the capture date, "
              "not a time between packets. Since each attack was captured at its own time, the column identifies the capture, hence the label.")

# ## 5. Nettoyage harmonisé et features alignées
#
# Mêmes règles pour toutes les versions, dans cet ordre :
#
# 1. retirer les identifiants (Flow ID, IP, port source, Timestamp, Label) et, si demandé, le port destination ;
# 2. convertir en numérique, remplacer ±inf par NaN (imputés plus tard **dans** le pipeline, donc sans fuite) ;
# 3. dédoublonner **avant** tout découpage, et retirer les groupes en conflit d'étiquette ;
# 4. retirer les colonnes de variance nulle.
#
# La table alignée (F4 et QR4) renomme les colonnes communes avec un nom neutre.

# **Étape 5.1 — Nettoyer avec les mêmes règles pour toutes les versions.**
# *Ce que fait la cellule :* retire les identifiants, convertit ±inf en NaN, supprime doublons et conflits **avant tout découpage** (sinon une même ligne pourrait être à la fois en train et en test), retire les colonnes constantes, puis construit la vue alignée (notions communes, renommées avec un nom neutre).
# *Pourquoi :* les NaN ne sont pas imputés ici : l'imputation se fait dans le Pipeline, ajustée sur le train seulement.
# *Sortie :* `T3_apres_nettoyage.csv`, et les objets `DATA` et `ALIGNED_DATA` utilisés partout ensuite.

# ============================================================================
# Cellule 29
# ============================================================================
# 5.1 Nettoyage
def clean(v, df):                                                    # nettoyage identique pour toutes les versions
    cols = feature_cols(v, df)                                       # features
    if DROP_DST_PORT:                                                # port destination (présent dans B)
        cols = [c for c in cols if _key(c) not in {"dstport", "destinationport"}]   # retiré (risque de fuite)
    X = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)   # numérique ; inf -> NaN (imputé dans le Pipeline)
    meta = df[["family", "orig_label", "source_file"]].reset_index(drop=True)   # informations conservées à part
    meta["row"] = np.arange(len(meta))                               # position dans l'échantillon brut DF_RAW (sert à retrouver les identifiants en 13.3)
    X = X.reset_index(drop=True)                                     # index aligné sur meta
    h = pd.util.hash_pandas_object(X, index=False)                   # empreinte de chaque ligne
    conflict_h = meta.assign(_h=h.values).groupby("_h")["family"].nunique()   # familles par groupe de lignes identiques
    conflict_h = set(conflict_h[conflict_h > 1].index)               # groupes en conflit d'étiquette
    keep = (~h.duplicated(keep="first")) & (~h.isin(conflict_h))     # ni doublon, ni conflit (AVANT tout découpage)
    X, meta = X[keep.values].reset_index(drop=True), meta[keep.values].reset_index(drop=True)   # lignes gardées
    zero_var = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]   # colonnes constantes
    X = X.drop(columns=zero_var)                                     # retirées
    print(f"[{v}] {len(df):,} -> {len(X):,} rows; {len(cols)} -> {X.shape[1]} features (zero variance removed: {zero_var})")   # bilan
    return X, meta                                                   # features nettoyées et informations

DATA = {}                                                            # données utilisées par la suite : version -> (X, y, meta)
for v in V:                                                          # pour chaque version
    X, meta = clean(v, DF_RAW[v])                                    # nettoyage
    DATA[v] = (X, make_target(meta), meta)                           # avec la cible

common = sorted(n for n, cols in ALIGNED.items() if all(cols[v] in DATA[v][0].columns for v in V))   # notions alignées restantes partout
ALIGNED_DATA = {v: DATA[v][0][[ALIGNED[n][v] for n in common]].set_axis(common, axis=1) for v in V}   # vues alignées (F4, transfert)
print("Aligned features available in all versions:", common)   # contrôle

clean_tbl = pd.DataFrame({v: {"rows_after_cleaning": len(DATA[v][0]), "features": DATA[v][0].shape[1],   # bilan
                              "aligned_features": len(common)} for v in V}).T
clean_tbl.to_csv(OUT / "tables" / "T3_after_cleaning.csv")          # tableau pour l'article
show(clean_tbl)                                                            # affichage

# ## 6. Étude comparative des trois versions
#
# Avant toute modélisation, on compare les versions (chacune, puis paire par paire) sur cinq plans :
#
# | Sous-partie | Question | Mesures |
# |---|---|---|
# | 6.1 | Les classes sont-elles réparties de la même façon ? | effectifs, parts, ratio de déséquilibre, entropie normalisée, divergence de Jensen-Shannon, V de Cramér |
# | 6.2 | Quelles mesures de dépendance sont légitimes ? | test de normalité de D'Agostino : il justifie (ou non) les mesures non paramétriques |
# | 6.3 | Les features communes portent-elles la même information sur la cible ? | NMI, rapport de corrélation η, Kruskal-Wallis (ε²), Spearman avec la cible binaire, un-contre-tous par famille, décalage de distribution (KS) |
# | 6.4 | Que valent les features présentes dans une seule version ? | NMI, redondance avec les features communes, gain de Macro-F1 au-delà des features communes |
# | 6.5 | Faut-il sélectionner, faire une ACP, ou rien ? | Bartlett (sphéricité), KMO, VIF, dimension effective, paires redondantes, règle de décision |
#
# Les mesures de dépendance sont calculées sur un sous-échantillon **équilibré par classe, avec le même nombre de lignes par classe dans toutes les versions**. Sinon, les écarts de répartition des classes entre versions fausseraient la comparaison.
#
# Cette étude est descriptive : les régimes F, la valeur de k et les espaces de recherche sont fixés avant elle. La seule décision qu'elle prend, inclure ou non le régime ACP (F5), ne regarde aucune étiquette de test.

# **Étape 6.1 — Comparer la répartition des classes.**
# *Ce que fait la cellule :* pour chaque version : effectifs et parts par famille, ratio de déséquilibre, entropie normalisée, part retirée par le nettoyage ; pour chaque paire : divergence de Jensen-Shannon et V de Cramér.
# *Pourquoi :* des versions du même trafic peuvent avoir des priors très différents, ce qui change à lui seul la Macro-F1.
# *Lecture :* avec un grand n le chi2 est toujours significatif ; regardez la divergence JS et le V de Cramér (taille d'effet).

# ============================================================================
# Cellule 32
# ============================================================================
# 6.1 Répartition des classes
from scipy import stats                                              # tests statistiques
from scipy.spatial.distance import jensenshannon                     # distance entre deux distributions
from scipy.stats import chi2_contingency                             # test du chi2 sur tableau de contingence
from sklearn.feature_selection import mutual_info_classif            # information mutuelle feature-cible
from sklearn.model_selection import train_test_split                 # découpage stratifié
from sklearn.metrics import f1_score                                 # F1 (macro)
from lightgbm import LGBMClassifier                                  # modèle rapide pour l'analyse descriptive 6.4
if HAS_MPL:                                                          # figures seulement si matplotlib fonctionne
    import matplotlib.pyplot as plt                                  # tracé
    plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})   # style sobre

def save(fig, name):                                                 # enregistre une figure en PNG et PDF
    for ext in ("png", "pdf"):                                       # deux formats
        fig.savefig(OUT / "figures" / f"{name}.{ext}", bbox_inches="tight", dpi=300)   # 300 dpi pour l'article
    plt.close("all")                                                       # affichage dans le notebook

def class_profile(counts):                                           # indicateurs de déséquilibre d'une version
    c = counts.reindex(FAMILIES).fillna(0)                           # comptes dans l'ordre des familles
    p = c / c.sum()                                                  # parts
    nz, cz = p[p > 0], c[c > 0]                                      # familles présentes
    return {"n_rows": int(c.sum()), "classes_present": int((c > 0).sum()),   # taille et nombre de classes
            "ratio_desequilibre (max/min)": round(float(cz.max() / cz.min()), 1),   # plus grande / plus petite classe
            "normalised_entropy (1 = balanced)": round(float(-(nz * np.log(nz)).sum() / np.log(len(FAMILIES))), 3),   # équilibre
            "majority_class": f"{c.idxmax()} ({100 * p.max():.1f} %)",   # famille dominante
            "minority_class": f"{cz.idxmin()} ({100 * p[p > 0].min():.2f} %)"}   # famille la plus rare

raw = {v: COUNTS[v]["raw"].reindex(FAMILIES).fillna(0) for v in V}  # lignes réelles par famille (périmètre commun)
cls_tbl = pd.DataFrame({                                             # tableau comparatif
    **{f"{v}_raw": raw[v] for v in V},                              # lignes réelles
    **{f"{v}_%": 100 * raw[v] / raw[v].sum() for v in V},            # parts réelles
    **{f"{v}_after_cleaning": DATA[v][2]["family"].value_counts().reindex(FAMILIES) for v in V},   # après nettoyage
    **{f"{v}_removed_by_cleaning_%": 100 * (1 - DATA[v][2]["family"].value_counts().reindex(FAMILIES)   # part retirée par le nettoyage
                                          / COUNTS[v]["sampled"].reindex(FAMILIES)) for v in V},
})
profile = pd.DataFrame({v: class_profile(raw[v]) for v in V})        # profil de chaque version
pair_rows = []                                                       # écarts de répartition entre versions
for a, b in PAIRS:                                                   # pour chaque paire
    pa, pb = (raw[a] / raw[a].sum()).to_numpy(), (raw[b] / raw[b].sum()).to_numpy()   # distributions
    cont = np.vstack([raw[a], raw[b]]); cont = cont[:, cont.sum(axis=0) > 0]   # tableau de contingence 2 x K
    chi2, p_chi2, _, _ = chi2_contingency(cont)                      # chi2
    pair_rows.append(dict(pair=f"{a}-{b}", divergence_JS=round(float(jensenshannon(pa, pb, base=2) ** 2), 4),   # écart de distribution
                          V_Cramer=round(float(np.sqrt(chi2 / cont.sum())), 4), chi2_p=p_chi2))   # taille d'effet et p
pair_cls = pd.DataFrame(pair_rows).set_index("pair")                # tableau des paires
cls_tbl.to_csv(OUT / "tables" / "C1_class_distribution.csv")        # tableau détaillé
profile.to_csv(OUT / "tables" / "C1b_class_profile.csv")            # profils
pair_cls.to_csv(OUT / "tables" / "C1c_pairwise_distribution_gaps.csv")   # écarts entre paires
display(profile); display(pair_cls); display(cls_tbl.round(2))       # affichage

if HAS_MPL:                                                          # figure C1
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(FAMILIES) * len(V) / 2 + 1.5))   # une figure
    yy = np.arange(len(FAMILIES)); h = 0.8 / len(V)                  # positions et épaisseur des barres
    for i, v in enumerate(V):                                        # une série par version
        ax.barh(yy + (i - (len(V) - 1) / 2) * h, cls_tbl[f"{v}_%"], height=h, label=f"{v} · {VERSIONS[v]['title']}")   # barres
    ax.set_yticks(yy, FAMILIES); ax.invert_yaxis(); ax.set_xscale("log")   # familles en ordonnée, échelle log
    ax.set_xlabel("Share of rows (%, log scale)"); ax.legend(frameon=False, loc="lower right", fontsize=8)   # axe et légende
    ax.set_title("Family distribution (common scope)")      # titre
    save(fig, "figC1_class_distribution")                           # enregistrement
print("With a very large n, chi2 is always significant: read the JS divergence and Cramér's V instead.")   # rappel

# **Étape 6.2 — Préparer une comparaison équitable et choisir les bonnes mesures.**
# *Ce que fait la cellule :* tire un sous-échantillon équilibré avec **le même nombre de lignes par classe dans toutes les versions**, sépare les features communes et propres à chaque version, puis teste la normalité de chaque feature (D'Agostino).
# *Pourquoi :* l'information mutuelle dépend des priors des classes ; à priors égaux, les versions deviennent comparables. Si la majorité des features n'est pas normale, les mesures non paramétriques sont justifiées.

# ============================================================================
# Cellule 34
# ============================================================================
# 6.2 Sous-échantillon équilibré commun, groupes de features et test de normalité
from scipy.stats import normaltest                                   # test de normalité de D'Agostino

BAL_PER_CLASS = 300 if DEMO else 5_000                               # lignes par classe (plafond) pour l'étude descriptive
GROUPS = {v: {"common": [ALIGNED[n][v] for n in common],           # features alignées de la version
              "specific": [c for c in DATA[v][0].columns if c not in {ALIGNED[n][v] for n in common}]} for v in V}   # les autres
NAME_COMMON = {ALIGNED[n][v]: n for n in common for v in V}          # nom réel -> nom commun

n_cls = {c: min([BAL_PER_CLASS] + [int((DATA[v][2]["family"] == c).sum()) for v in V]) for c in FAMILIES}   # même effectif par classe partout
rng = np.random.default_rng(GLOBAL_SEED)                             # hasard reproductible
def balanced_idx(fam):                                               # indices d'un sous-échantillon équilibré
    return np.concatenate([rng.choice(np.where(fam.values == c)[0], size=n, replace=False)   # n lignes tirées par classe
                           for c, n in n_cls.items() if n > 0])      # pour chaque classe présente
BAL = {}                                                             # sous-échantillons équilibrés
for v in V:                                                          # pour chaque version
    fam = DATA[v][2]["family"]                                       # familles
    i = balanced_idx(fam)                                            # tirage
    BAL[v] = (DATA[v][0].iloc[i].reset_index(drop=True), fam.iloc[i].reset_index(drop=True))   # features et familles
print("Rows per class in the balanced subsample:", n_cls)   # effectifs réels (à citer dans l'article)
print({v: {g: len(c) for g, c in GROUPS[v].items()} for v in V})     # nombre de features par groupe

norm_rows = []                                                       # résultats du test de normalité
for v, (X, _) in BAL.items():                                        # pour chaque version
    for c in X.columns:                                              # pour chaque feature
        x = X[c].dropna()                                            # valeurs non manquantes
        if x.nunique() < 3:                                          # trop peu de valeurs distinctes
            continue                                                 # test non pertinent
        stat, p = normaltest(x)                                      # test de normalité
        norm_rows.append(dict(version=v, feature=c, p_normality=p, skewness=x.skew(), kurtosis=x.kurt()))   # résultats
norm = pd.DataFrame(norm_rows)                                       # tableau
norm_sum = norm.groupby("version").agg(features_tested=("feature", "size"),   # nb de features testées
                                       share_non_normal=("p_normality", lambda p: float((p < 0.05).mean())),   # part non normale
                                       skewness_median=("skewness", "median"))   # asymétrie typique
norm.to_csv(OUT / "tables" / "C2_feature_normality.csv", index=False)   # tableau détaillé
display(norm_sum.round(3))                                           # résumé
print("If most features are not normal, Pearson and the F ANOVA are not suitable: "   # justification
      "mutual information, Spearman, Kruskal-Wallis and ranks are used.")

# **Étape 6.3 — Lien entre chaque feature et la cible, version par version.**
# *Ce que fait la cellule :* calcule pour chaque feature la NMI, le rapport de corrélation η sur les rangs, le ε² de Kruskal-Wallis, le Spearman avec la cible binaire, les corrélations un-contre-tous par famille ; pour chaque paire, l'accord des classements NMI des notions communes et leur décalage de distribution (KS).
# *Pourquoi :* si une même notion n'a pas le même pouvoir prédictif selon la version, la sélection et le transfert ne peuvent pas donner les mêmes résultats.
# *Sorties :* `C3`, `C4`, `C4b`, `C5`, figures C2 (une par paire) et C3 (une par version).

# ============================================================================
# Cellule 36
# ============================================================================
# 6.3 Lien feature-cible ; features communes comparées entre versions
from scipy.stats import spearmanr, kruskal, ks_2samp, rankdata       # corrélation de rang, Kruskal-Wallis, KS, rangs

def entropy_nats(y):                                                 # entropie de la cible (normalise l'information mutuelle)
    p = y.value_counts(normalize=True).to_numpy()                    # parts des classes
    return float(-(p * np.log(p)).sum())                             # entropie en nats

def target_stats(X, fam, seed=GLOBAL_SEED):                          # dépendance de chaque feature avec la famille
    Xf = X.fillna(X.median())                                        # imputation médiane
    codes = fam.astype("category").cat.codes.to_numpy()              # familles codées en entiers
    nmi = mutual_info_classif(Xf, codes, random_state=seed) / entropy_nats(fam)   # information mutuelle normalisée (0 à 1)
    rows = []                                                        # une ligne par feature
    for j, c in enumerate(X.columns):                                # pour chaque feature
        r = rankdata(Xf[c].to_numpy())                               # rangs
        groups = [r[codes == k] for k in np.unique(codes)]           # rangs par famille
        ss_tot = ((r - r.mean()) ** 2).sum()                         # variance totale des rangs
        ss_bet = sum(len(g) * (g.mean() - r.mean()) ** 2 for g in groups)   # variance entre familles
        if Xf[c].nunique() > 1:                                      # feature non constante
            H, p_kw = kruskal(*[Xf[c].to_numpy()[codes == k] for k in np.unique(codes)])   # Kruskal-Wallis
            eps2 = H / (len(r) - 1)                                  # taille d'effet epsilon²
        else:                                                        # feature constante
            H, p_kw, eps2 = np.nan, np.nan, 0.0                      # aucune information
        rho_bin = spearmanr(Xf[c], (fam != "Benign").astype(int))[0] if Xf[c].nunique() > 1 else 0.0   # lien attaque / bénin
        rows.append(dict(feature=c, NMI=nmi[j], eta=np.sqrt(ss_bet / ss_tot) if ss_tot > 0 else 0.0,   # NMI, rapport de corrélation
                         KW_epsilon2=eps2, KW_p=p_kw, spearman_binary=abs(np.nan_to_num(rho_bin))))   # Kruskal-Wallis, Spearman
    return pd.DataFrame(rows).set_index("feature")                   # tableau par feature

def ovr_spearman(X, fam, cols):                                      # corrélation de chaque feature avec chaque famille (un contre tous)
    Xf = X[cols].fillna(X[cols].median())                            # imputation médiane
    return pd.DataFrame({k: [spearmanr(Xf[c], (fam == k).astype(int))[0] if Xf[c].nunique() > 1 else 0.0 for c in cols]   # Spearman
                         for k in FAMILIES}, index=cols)             # matrice features x familles

TS = {v: target_stats(*BAL[v]) for v in V}                           # mesures pour chaque version
for v in V:                                                          # pour chaque version
    TS[v]["group_type"] = np.where(TS[v].index.isin(GROUPS[v]["common"]), "common", f"specific to {v}")   # groupe
    TS[v]["NMI_rank"] = TS[v]["NMI"].rank(ascending=False).astype(int)   # rang par information
    TS[v].to_csv(OUT / "tables" / f"C3_feature_target_link_{v}.csv")  # tableau

common_cmp = pd.DataFrame({**{f"NMI_{v}": [TS[v].loc[ALIGNED[n][v], "NMI"] for n in common] for v in V},   # NMI par version
                           **{f"rank_{v}": [TS[v].loc[ALIGNED[n][v], "NMI_rank"] for n in common] for v in V}},   # rang par version
                          index=common)                              # une ligne par notion commune
rank_rows = []                                                       # accord des classements et décalages, par paire
for a, b in PAIRS:                                                   # pour chaque paire
    rho = spearmanr(common_cmp[f"NMI_{a}"], common_cmp[f"NMI_{b}"])  # accord des classements NMI
    ks_g = [ks_2samp(BAL[a][0][ALIGNED[n][a]].dropna(), BAL[b][0][ALIGNED[n][b]].dropna()).statistic for n in common]   # décalage global
    common_cmp[f"KS_{a}-{b}"] = ks_g                                 # décalage par notion
    rank_rows.append(dict(pair=f"{a}-{b}", rank_rho_NMI=rho[0], p=rho[1], KS_median=np.median(ks_g)))   # bilan de la paire
rank_tbl = pd.DataFrame(rank_rows).set_index("pair")                # tableau des paires
common_cmp.to_csv(OUT / "tables" / "C4_common_features_across_versions.csv")   # tableau
rank_tbl.to_csv(OUT / "tables" / "C4b_pairwise_ranking_agreement.csv")   # tableau
display(rank_tbl.round(3)); display(common_cmp.round(3))             # affichage

OVR = {v: ovr_spearman(*BAL[v], GROUPS[v]["common"]).rename(index=NAME_COMMON) for v in V}   # un-contre-tous par version
for v in V:                                                          # sauvegarde
    OVR[v].to_csv(OUT / "tables" / f"C5_one_vs_rest_{v}.csv")     # tableau

if HAS_MPL:                                                          # figure C2 : un panneau par paire
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(4.6 * len(PAIRS), 4.4))   # panneaux
    for ax, (a, b) in zip(np.atleast_1d(axes), PAIRS):               # pour chaque paire
        ax.scatter(common_cmp[f"NMI_{b}"], common_cmp[f"NMI_{a}"], s=26)   # un point par notion commune
        for n, r in common_cmp.iterrows():                           # étiquettes
            ax.annotate(n, (r[f"NMI_{b}"], r[f"NMI_{a}"]), fontsize=7, xytext=(3, 2), textcoords="offset points")   # nom
        lim = [0, common_cmp[[f"NMI_{a}", f"NMI_{b}"]].to_numpy().max() * 1.1]   # bornes
        ax.plot(lim, lim, ls="--", lw=0.8, color="grey"); ax.set_xlim(lim); ax.set_ylim(lim)   # diagonale = même information
        ax.set_xlabel(f"NMI in {b}"); ax.set_ylabel(f"NMI in {a}")   # axes
        ax.set_title(f"{a} vs {b}: rank rho = {rank_tbl.loc[f'{a}-{b}', 'rank_rho_NMI']:.2f}", fontsize=9)   # titre
    fig.tight_layout()                                               # mise en page
    save(fig, "figC2_NMI_common_pairs")                           # enregistrement

if HAS_MPL:                                                          # figure C3 : un-contre-tous, un panneau par version
    fig, axes = plt.subplots(1, len(V), figsize=(4.6 * len(V), 0.32 * len(common) + 1.8), sharey=True)   # panneaux
    for ax, v in zip(np.atleast_1d(axes), V):                        # pour chaque version
        im = ax.imshow(OVR[v].values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")   # carte de chaleur
        ax.set_xticks(range(len(FAMILIES)), FAMILIES, rotation=40, ha="right"); ax.set_yticks(range(len(common)), OVR[v].index)   # étiquettes
        ax.set_title(f"{v}: one-vs-rest Spearman", fontsize=9)   # titre
    fig.colorbar(im, ax=axes, shrink=0.7, label="rho")               # échelle
    save(fig, "figC3_one_vs_rest_common")                       # enregistrement

# **Étape 6.4 — Évaluer les features propres à chaque version.**
# *Ce que fait la cellule :* pour chaque feature non alignée, mesure son information sur la cible et sa redondance avec la feature commune la plus proche ; puis compare un modèle entraîné sur les communes seules, les propres seules et toutes les features.
# *Pourquoi :* c'est la question « que perd-on en se limitant aux features communes ? ». Une feature informative et peu redondante (`information_propre = oui`) porte une information que les autres versions n'ont pas.
# *Sorties :* `C6`, `C7`, figure C4.

# ============================================================================
# Cellule 38
# ============================================================================
# 6.4 Features propres à chaque version : information, redondance, gain
def exclusive_table(v):                                              # analyse des features propres à une version
    X, fam = BAL[v]                                                  # sous-échantillon équilibré
    own, com = GROUPS[v]["specific"], GROUPS[v]["common"]           # features propres et communes
    if not own or not com:                                           # rien à comparer
        return pd.DataFrame(columns=["NMI", "max_redundancy", "unique_information"])   # tableau vide
    Xf = X.fillna(X.median())                                        # imputation médiane
    rho = pd.DataFrame(spearmanr(Xf[own + com]).statistic, index=own + com, columns=own + com)   # corrélations de Spearman
    rows = []                                                        # une ligne par feature propre
    for c in own:                                                    # pour chaque feature propre
        r = rho.loc[c, com].abs()                                    # corrélation avec chaque feature commune
        rows.append(dict(feature=c, NMI=TS[v].loc[c, "NMI"], KW_epsilon2=TS[v].loc[c, "KW_epsilon2"],   # information sur la cible
                         spearman_binary=TS[v].loc[c, "spearman_binary"],   # lien attaque / bénin
                         max_redundancy=r.max(), closest_common_feature=NAME_COMMON.get(r.idxmax(), r.idxmax())))   # redondance
    t = pd.DataFrame(rows).set_index("feature").sort_values("NMI", ascending=False)   # tri par information
    t["unique_information"] = np.where((t["NMI"] >= t["NMI"].quantile(0.5)) & (t["max_redundancy"] < 0.7), "yes", "no")   # informative ET peu redondante
    return t                                                         # tableau

EXCL = {v: exclusive_table(v) for v in V}                            # tableaux par version
for v in V:                                                          # pour chaque version
    EXCL[v].to_csv(OUT / "tables" / f"C6_specific_features_{v}.csv")  # tableau
    print(f"{v}: {len(EXCL[v])} specific features, of which {int((EXCL[v]['unique_information'] == 'yes').sum())} "   # bilan
          "are informative AND weakly redundant with the common ones")
    display(EXCL[v].head(10).round(3))                               # 10 plus informatives

gain_rows = []                                                       # gain des features propres au-delà des communes (descriptif)
for v in V:                                                          # pour chaque version
    X, fam = BAL[v]                                                  # sous-échantillon équilibré
    y_ = fam.astype("category").cat.codes.to_numpy()                 # cible en entiers
    sets = {"common only": GROUPS[v]["common"], "specific only": GROUPS[v]["specific"],   # trois jeux de features
            "all_features": GROUPS[v]["common"] + GROUPS[v]["specific"]}
    for s in SEEDS:                                                  # plusieurs graines
        itr, ite = train_test_split(np.arange(len(y_)), test_size=0.3, stratify=y_, random_state=s)   # découpage 70/30
        for name, cols in sets.items():                              # pour chaque jeu
            if not cols: continue                                    # jeu vide
            m = LGBMClassifier(n_estimators=200, verbose=-1, random_state=s, n_jobs=N_JOBS)   # modèle rapide, réglage fixe
            m.fit(X.iloc[itr][cols], y_[itr])                        # entraînement
            gain_rows.append(dict(version=v, feature_set=name, seed=s, n_features=len(cols),   # Macro-F1 sur la partie test
                                  macro_f1=f1_score(y_[ite], m.predict(X.iloc[ite][cols]), average="macro")))
gain = pd.DataFrame(gain_rows).groupby(["version", "feature_set"]).agg(n_features=("n_features", "first"),   # moyenne par jeu
                                                             macro_f1=("macro_f1", "mean"), std=("macro_f1", "std"))
gain.to_csv(OUT / "tables" / "C7_specific_features_gain.csv")         # tableau
display(gain.round(4))                                               # affichage

if HAS_MPL:                                                          # figure C4
    fig, axes = plt.subplots(1, len(V), figsize=(5 * len(V), 4))     # un panneau par version
    for ax, v in zip(np.atleast_1d(axes), V):                        # pour chaque version
        t = EXCL[v].head(10).iloc[::-1]                              # 10 plus informatives, de bas en haut
        col = ["#c0504d" if r < 0.7 else "#9aa5b1" for r in t["max_redundancy"]]   # rouge = peu redondante
        ax.barh(t.index, t["NMI"], color=col)                        # barres d'information
        for i, (n, r) in enumerate(t.iterrows()):                    # annotation de la redondance
            ax.text(r["NMI"], i, f"  red. {r['max_redundancy']:.2f}", va="center", fontsize=7)   # valeur
        ax.set_xlabel("NMI with the family"); ax.set_title(f"Specific to {v} (red = weakly redundant)", fontsize=9)   # axe et titre
    fig.tight_layout()                                               # mise en page
    save(fig, "figC4_specific_features")                              # enregistrement

# ### 6.5 Faut-il réduire la dimension ? Sélection, ACP ou rien
#
# Quatre diagnostics, calculés sur les features standardisées du sous-échantillon équilibré :
#
# - **Test de sphéricité de Bartlett** : H0 = la matrice de corrélation est l'identité (features indépendantes). Le rejeter montre qu'il y a de la redondance à exploiter. Avec un grand n, il est presque toujours rejeté : c'est une condition nécessaire, pas suffisante.
# - **KMO (Kaiser-Meyer-Olkin)** : part de variance commune. En dessous de 0,5, l'ACP n'est pas recommandée ; à partir de 0,6, elle est acceptable ; à partir de 0,8, elle est bonne.
# - **VIF** (facteur d'inflation de la variance) : au-dessus de 10, multicolinéarité forte, nuisible aux modèles linéaires.
# - **Dimension effective** : nombre de composantes pour 95 % de la variance, rapporté au nombre de features.
#
# Règle de décision, fixée **avant** de voir les résultats :
#
# 1. si Bartlett rejette H0, que KMO ≥ 0,6 et que la dimension effective est ≤ 50 % des features, l'ACP est justifiée : on ajoute le régime **F5_pca** (k composantes, pour comparer à taille égale avec F1–F3) ;
# 2. dans tous les cas, la sélection reste le régime principal. Pour l'IoT, elle réduit le coût d'extraction des features sur l'équipement, alors qu'une ACP exige toujours d'extraire toutes les features d'origine. Elle garde aussi des variables interprétables.

# **Étape 6.5 — Justifier statistiquement la réduction de dimension.**
# *Ce que fait la cellule :* calcule le test de sphéricité de Bartlett, le KMO global et par feature, les VIF, la dimension effective (composantes pour 95 % de variance), les paires très corrélées, puis applique la règle de décision écrite ci-dessus.
# *Pourquoi :* la sélection de features et l'ACP doivent être justifiées, pas supposées. Le régime F5_pca n'est ajouté que si la règle le dit (ou si `PCA_REGIME = "oui"`).
# *Sorties :* `C8`, `C9`, figure C5.

# ============================================================================
# Cellule 41
# ============================================================================
# 6.5 Diagnostics de réduction de dimension et décision ACP
from sklearn.decomposition import PCA                                # analyse en composantes principales

def drop_constant_and_duplicate(X):                                  # retire ce qui rend la matrice de corrélation singulière
    X = X.loc[:, X.nunique() > 1]                                    # colonnes constantes
    return X.T.drop_duplicates().T                                   # colonnes strictement identiques

def bartlett_sphericity(R, n):                                       # test de sphéricité de Bartlett
    p = R.shape[0]                                                   # nombre de variables
    sign, logdet = np.linalg.slogdet(R)                              # log du déterminant de la matrice de corrélation
    if sign <= 0:                                                    # matrice singulière (colinéarité parfaite)
        return np.inf, 0.0, p * (p - 1) / 2                          # H0 rejetée de fait
    chi2 = -(n - 1 - (2 * p + 5) / 6) * logdet                       # statistique du test
    df = p * (p - 1) / 2                                             # degrés de liberté
    return chi2, stats.chi2.sf(chi2, df), df                         # statistique, p, ddl

def kmo(R):                                                          # indice de Kaiser-Meyer-Olkin
    inv = np.linalg.pinv(R)                                          # inverse (pseudo-inverse par sécurité)
    d = np.sqrt(np.outer(np.diag(inv), np.diag(inv)))                # normalisation
    partial = -inv / d                                               # corrélations partielles
    off = ~np.eye(R.shape[0], dtype=bool)                            # hors diagonale
    r2, p2 = (R[off] ** 2).sum(), (partial[off] ** 2).sum()          # sommes des carrés
    per_var = ((R ** 2) * off).sum(0) / (((R ** 2) * off).sum(0) + ((partial ** 2) * off).sum(0))   # KMO par variable
    return r2 / (r2 + p2), per_var                                   # KMO global et par variable

def kmo_label(k):                                                    # lecture du KMO selon Kaiser (1974, Psychometrika 39(1))
    return ("unacceptable" if k < 0.5 else "miserable" if k < 0.6 else "mediocre" if k < 0.7   # unacceptable, miserable, mediocre
            else "middling" if k < 0.8 else "meritorious" if k < 0.9 else "marvelous")   # middling, meritorious, marvelous

diag_rows, pca_curves, vif_tables = [], {}, {}                       # résultats
for v, (X, _) in BAL.items():                                        # pour chaque version
    Xd = drop_constant_and_duplicate(X.fillna(X.median()))           # données propres
    Z = (Xd - Xd.mean()) / Xd.std(ddof=0)                            # standardisation
    R = np.corrcoef(Z.to_numpy(), rowvar=False)                      # matrice de corrélation
    chi2_b, p_b, df_b = bartlett_sphericity(R, len(Z))               # Bartlett
    k_all, k_var = kmo(R)                                            # KMO
    vif = pd.Series(np.diag(np.linalg.pinv(R)), index=Xd.columns).sort_values(ascending=False)   # VIF = diagonale de l'inverse
    vif_tables[v] = vif                                              # gardé pour la figure
    ev = PCA().fit(Z).explained_variance_ratio_                      # variance expliquée par composante
    pca_curves[v] = np.cumsum(ev)                                    # variance cumulée
    d95 = int(np.searchsorted(np.cumsum(ev), 0.95) + 1)              # composantes pour 95 % de variance
    rho = np.abs(np.corrcoef(Z.to_numpy(), rowvar=False))            # corrélations absolues
    n_pairs = int(((rho > 0.95) & ~np.eye(len(rho), dtype=bool)).sum() // 2)   # paires quasi redondantes
    diag_rows.append({                                               # bilan de la version
        "version": v, "features_used": Xd.shape[1], "n_rows": len(Z),   # dimensions
        "Bartlett_chi2": chi2_b, "Bartlett_df": df_b, "Bartlett_p": p_b,     # Bartlett
        "KMO_global": k_all, "KMO_reading": kmo_label(k_all),                 # KMO
        "VIF_>10 (nb)": int((vif > 10).sum()), "VIF_max": float(vif.max()),   # multicolinéarité
        "pairs_|rho|>0.95": n_pairs,                                         # redondance
        "components_95%": d95, "effective_dimension_%": 100 * d95 / Xd.shape[1],   # dimension effective
        "component_1_%": 100 * ev[0],                                        # poids de la première composante
    })
    pd.DataFrame({"KMO_par_feature": pd.Series(k_var, index=Xd.columns), "VIF": vif}).to_csv(   # détail par feature
        OUT / "tables" / f"C8_KMO_VIF_by_feature_{v}.csv")
diag = pd.DataFrame(diag_rows).set_index("version")                  # tableau des diagnostics

def pca_decision(r):                                                 # règle de décision fixée à l'avance
    ok = (r["Bartlett_p"] < 0.05) and (r["KMO_global"] >= 0.6) and (r["effective_dimension_%"] <= 50)   # trois conditions
    return "PCA justified" if ok else "PCA not justified"            # verdict
diag["PCA_decision"] = diag.apply(pca_decision, axis=1)              # verdict par version
diag.to_csv(OUT / "tables" / "C9_dimension_reduction_diagnostics.csv")   # tableau pour l'article
display(diag.T)                                                      # affichage
print("Note: Bartlett's test assumes multivariate normality (rejected in 6.2) and becomes significant as soon as n is large; "   # limite à rappeler
      "it is necessary but not very informative here. The decision rests in practice on KMO and the effective dimension.")

USE_PCA = (diag["PCA_decision"] == "PCA justified").any() if PCA_REGIME == "auto" else (PCA_REGIME == "yes")   # décision finale
if USE_PCA and "F5_pca" not in F_REGIMES:                            # ACP retenue
    F_REGIMES = F_REGIMES + ["F5_pca"]                               # ajoutée pour TOUTES les versions (plan équilibré)
print("PCA regime added (F5_pca)" if USE_PCA else "PCA regime not added: diagnostics do not justify it")   # verdict
print("Feature regimes kept:", F_REGIMES)                    # régimes de la boucle

if HAS_MPL:                                                          # figure C5
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))                # deux panneaux
    for v, c in pca_curves.items():                                  # courbe de variance cumulée
        axes[0].plot(np.arange(1, len(c) + 1), 100 * c, marker=".", label=f"{v}")   # une par version
    axes[0].axhline(95, ls="--", lw=0.8, color="grey"); axes[0].set_xlabel("Number of components")   # seuil 95 %
    axes[0].set_ylabel("Cumulative variance (%)"); axes[0].legend(frameon=False); axes[0].set_title("PCA: explained variance")   # axes et titre
    for v, vif in vif_tables.items():                                # VIF triés
        axes[1].plot(np.arange(1, len(vif) + 1), np.clip(vif.to_numpy(), 1, 1e4), marker=".", label=f"{v}")   # une courbe par version
    axes[1].axhline(10, ls="--", lw=0.8, color="grey"); axes[1].set_yscale("log")   # seuil VIF = 10
    axes[1].set_xlabel("Features sorted by VIF"); axes[1].set_ylabel("VIF (log, truncated at 10,000)")   # axes
    axes[1].legend(frameon=False); axes[1].set_title("Multicollinearity")   # légende et titre
    fig.tight_layout()                                               # mise en page
    save(fig, "figC5_PCA_VIF")                                       # enregistrement

# **Étape 6.6 — Comparer la structure de corrélation des features communes.**
# *Ce que fait la cellule :* calcule la matrice de Spearman des notions communes dans chaque version, et l'écart absolu moyen pour chaque paire.
# *Pourquoi :* si les mêmes notions ne sont pas liées entre elles de la même manière, un modèle appris sur une version ne se transpose pas tel quel à une autre (lien avec QR4).
# *Sorties :* `C10`, figure C6.

# ============================================================================
# Cellule 43
# ============================================================================
# 6.6 Structure de corrélation des features communes : comparaison entre versions
CORR = {v: BAL[v][0][GROUPS[v]["common"]].rename(columns=NAME_COMMON)[common].corr(method="spearman") for v in V}   # corrélations par version
off = ~np.eye(len(common), dtype=bool)                               # hors diagonale
struct = pd.DataFrame([dict(pair=f"{a}-{b}", gap_mean=float(np.nanmean((CORR[a] - CORR[b]).abs().to_numpy()[off])))   # |rho_a - rho_b| moyen
                       for a, b in PAIRS]).set_index("pair")        # une ligne par paire
struct.to_csv(OUT / "tables" / "C10_correlation_structure_gap.csv")   # tableau
display(struct.round(3))                                             # affichage

if HAS_MPL:                                                          # figure C6 : une matrice par version
    fig, axes = plt.subplots(1, len(V), figsize=(4.8 * len(V), 4.4))  # panneaux
    for ax, v in zip(np.atleast_1d(axes), V):                        # pour chaque version
        im = ax.imshow(CORR[v].values, cmap="RdBu_r", vmin=-1, vmax=1)   # carte de chaleur
        ax.set_xticks(range(len(common)), common, rotation=90, fontsize=7); ax.set_yticks(range(len(common)), common, fontsize=7)   # étiquettes
        ax.set_title(f"{v}: Spearman", fontsize=9)                  # titre
    fig.colorbar(im, ax=axes, shrink=0.75)                           # échelle
    save(fig, "figC6_correlation_structure")                         # enregistrement

# ## 7. Protocole expérimental
#
# **Découpage en trois parties (train / validation / test)**, refait pour chaque graine et partagé par toutes les configurations de cette graine (plan apparié) :
#
# ```
# données nettoyées ─┬─► train (70 %) ──────► ajuste le Pipeline : imputation → standardisation → sélection F → modèle
#                    ├─► validation (15 %) ─► choisit les hyperparamètres (H1, H2) ; mesure l'écart validation/test
#                    └─► test (15 %) ───────► une seule évaluation, après ré-entraînement sur train + validation
# ```
#
# Tout le prétraitement est **dans** le `Pipeline` scikit-learn : l'imputation, la standardisation, la sélection et l'ACP sont ajustées sur le train seulement, puis appliquées telles quelles à la validation et au test. Aucune statistique ne fuit du test. `SPLIT_MODE = "group"` fait les trois coupes par fichier de capture (utile pour B).
#
# Pourquoi trois parties plutôt qu'une validation croisée imbriquée : avec des centaines de milliers de lignes, une validation unique de 15 % est stable et le coût est divisé par le nombre de plis ; la variance due au découpage est capturée par les graines.
#
# **Régimes de features (F)** :
#
# | Code | Méthode | Justification | Taille |
# |---|---|---|---|
# | F0_all | Toutes les features nettoyées | Référence | toutes |
# | F1_mi | Filtre : information mutuelle (SelectKBest) | Non paramétrique, capte le non-linéaire (6.2) | k |
# | F2_embedded | Embarquée : importance ExtraTrees | Interactions, rapide | k |
# | F3_rfe | Wrapper : RFE avec LightGBM | Tient compte de la redondance (6.5) | k |
# | F4_aligned | Notions communes à toutes les versions | Comparabilité inter-versions, transfert (6.3) | 14 |
# | F5_pca | ACP, k composantes | Seulement si 6.5 la justifie | k |
#
# **Régimes d'hyperparamètres (H)** : H0 = défauts de la librairie ; H1 = recherche aléatoire ; H2 = TPE (bayésien). H1 et H2 ont le même budget `N_TRIALS`, et chaque essai est jugé sur la Macro-F1 de **validation**.
#
# **Modèles** : Random Forest et LightGBM, régression logistique, MLP.
#
# **Déséquilibre des classes (`IMBALANCE`)**, traité **uniquement sur les données d'ajustement** :
#
# - par défaut `class_weight` : chaque modèle calcule ses poids à partir des seules lignes passées à `fit()`, donc du train (puis de train + validation pour le modèle final). Le MLP n'acceptant pas de poids de classes, il reçoit un sur-échantillonnage aléatoire ;
# - `ros`, `rus`, `smote` : un échantillonneur est placé dans le Pipeline `imblearn`, qui ne l'exécute que pendant `fit()`. La validation et le test gardent leur distribution réelle ;
# - `none` : contrôle sans traitement.
#
# La stratégie est fixée et non réglée, pour ne pas confondre rééquilibrage et hyperparamètres. Pour la tester comme facteur, relancez la boucle avec une autre valeur : les résultats sont stockés séparément.
#
# La métrique principale reste la Macro-F1 (chaque classe pèse autant), complétée par le rappel par famille.

# **Étape 7.1 — Briques du protocole.**
# *Ce que fait la cellule :* définit les modèles, leurs espaces de recherche, le pipeline (imputation → standardisation → rééquilibrage → sélection → modèle), le découpage 3 voies et le réglage Optuna. La sélection F1-F3 est calculée **une seule fois** par (version, régime, graine), sur le train seulement, puis réutilisée par tous les modèles et tous les essais.
# *Pourquoi :* la sélection ne dépend pas des hyperparamètres ; la refaire à chaque essai multipliait le temps sans rien changer au protocole. Le test n'intervient jamais.

# ============================================================================
# Cellule 46
# ============================================================================
# 7.1 Briques du protocole : modèles, espaces de recherche, pipeline, découpage 3 voies, réglage
import optuna                                                        # recherche d'hyperparamètres (aléatoire et TPE)
from imblearn.pipeline import Pipeline                               # comme sklearn, mais les échantillonneurs n'agissent que pendant fit()
from imblearn.over_sampling import RandomOverSampler, SMOTE          # sur-échantillonnage aléatoire et SMOTE
from imblearn.under_sampling import RandomUnderSampler               # sous-échantillonnage aléatoire
from sklearn.impute import SimpleImputer                             # imputation des valeurs manquantes
from sklearn.preprocessing import StandardScaler, LabelEncoder       # standardisation, codage de la cible
from sklearn.decomposition import PCA                                # ACP (régime F5)
from sklearn.feature_selection import SelectKBest, SelectFromModel, RFE   # sélection filtre, embarquée, wrapper
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier   # Random Forest ; ExtraTrees pour la sélection F2
from sklearn.linear_model import LogisticRegression                  # régression logistique
from sklearn.neural_network import MLPClassifier                     # perceptron multicouche
from sklearn.model_selection import StratifiedGroupKFold             # découpage par groupe (fichier de capture)
from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score, recall_score   # métriques complémentaires
from functools import partial                                        # fixe un argument d'une fonction

optuna.logging.set_verbosity(optuna.logging.WARNING)                 # Optuna silencieux

FIXED = {                                                            # paramètres fixés hors réglage (identiques en H0, H1, H2)
    "rf": dict(n_jobs=N_JOBS),                                       # RF : tous les cœurs
    "lgbm": dict(verbose=-1, n_jobs=N_JOBS),                         # LightGBM : silencieux, tous les cœurs
    "logreg": dict(max_iter=2000),                                   # assez d'itérations pour converger
    "mlp": dict(max_iter=300, early_stopping=True),                  # arrêt précoce sur une validation interne
}
CLASS_WEIGHT = {"rf": "balanced_subsample", "lgbm": "balanced", "logreg": "balanced"}   # poids de classes, calculés sur les seules données de fit()

def make_model(name, params, seed):                                  # construit un modèle avec ses paramètres
    p = {**FIXED[name], **params}                                    # paramètres fixes + paramètres réglés
    if IMBALANCE == "class_weight" and name in CLASS_WEIGHT:         # stratégie par poids
        p["class_weight"] = CLASS_WEIGHT[name]                       # poids inverses aux fréquences
    if name == "rf": return RandomForestClassifier(random_state=seed, **p)   # Random Forest
    if name == "lgbm": return LGBMClassifier(random_state=seed, **p)  # LightGBM
    if name == "logreg": return LogisticRegression(random_state=seed, **p)   # régression logistique
    if name == "mlp": return MLPClassifier(random_state=seed, **p)   # MLP
    raise ValueError(name)                                           # nom inconnu

def suggest(trial, name):                                            # espace de recherche de chaque modèle
    if name == "rf":                                                 # Random Forest
        return dict(n_estimators=trial.suggest_int("n_estimators", 50, N_EST_MAX, step=50),   # nombre d'arbres
                    max_depth=trial.suggest_categorical("max_depth", [None, 10, 20, 30, 40]),   # profondeur maximale
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),   # taille minimale des feuilles
                    max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]))   # features testées par nœud
    if name == "lgbm":                                               # LightGBM
        return dict(num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),   # complexité des arbres
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),   # pas d'apprentissage
                    n_estimators=trial.suggest_int("n_estimators", 50, N_EST_MAX, step=50),   # nombre d'arbres
                    min_child_samples=trial.suggest_int("min_child_samples", 5, 100, log=True),   # lignes minimales par feuille
                    subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,   # sous-échantillonnage des lignes
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),   # sous-échantillonnage des colonnes
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True))   # régularisation L2
    if name == "logreg":                                             # régression logistique
        return dict(C=trial.suggest_float("C", 1e-3, 1e2, log=True))  # inverse de la régularisation
    if name == "mlp":                                                # MLP
        hl = trial.suggest_categorical("hidden", ["64", "128", "128-64", "256-128"])   # architecture (couches cachées)
        return dict(hidden_layer_sizes=tuple(int(x) for x in hl.split("-")),   # texte -> tuple de tailles
                    alpha=trial.suggest_float("alpha", 1e-6, 1e-2, log=True),   # régularisation L2
                    learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True))   # pas d'apprentissage

def make_selector(F, seed, n_cols):                                  # étape de sélection selon le régime F
    k = min(K_FEATURES, n_cols)                                      # k features (au plus le nombre disponible)
    if F in ("F0_all", "F4_aligned"):                                # toutes les features (F4 : déjà restreint aux alignées)
        return "passthrough"                                         # aucune sélection
    if F == "F1_mi":                                                 # filtre
        return SelectKBest(partial(mutual_info_classif, random_state=seed), k=k)   # k meilleures par information mutuelle
    if F == "F2_embedded":                                           # embarquée
        return SelectFromModel(ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=N_JOBS),   # importance ExtraTrees
                               max_features=k, threshold=-np.inf)    # exactement k features
    if F == "F3_rfe":                                                # wrapper
        return RFE(LGBMClassifier(n_estimators=100, verbose=-1, random_state=seed, n_jobs=N_JOBS),   # élimination récursive avec LightGBM
                   n_features_to_select=k, step=0.2)                 # 20 % retirées à chaque tour
    if F == "F5_pca":                                                # ACP (si justifiée en 6.5)
        return PCA(n_components=k, random_state=seed)                # k composantes
    raise ValueError(F)                                              # régime inconnu

def make_sampler(model, seed):                                       # étape de rééquilibrage (seulement pendant fit())
    if IMBALANCE == "class_weight":                                  # stratégie par poids
        return RandomOverSampler(random_state=seed) if model == "mlp" else "passthrough"   # le MLP n'a pas de class_weight
    if IMBALANCE == "ros": return RandomOverSampler(random_state=seed)   # sur-échantillonnage aléatoire
    if IMBALANCE == "rus": return RandomUnderSampler(random_state=seed)  # sous-échantillonnage aléatoire
    if IMBALANCE == "smote": return SMOTE(random_state=seed, k_neighbors=3)   # SMOTE
    return "passthrough"                                             # aucun traitement

def make_pipeline(model, F, params, seed, n_cols):                   # chaîne complète, ajustée sur le train uniquement
    # Ordre : imputer -> standardiser -> rééquilibrer -> sélectionner -> modèle.
    need_scale = model in ("logreg", "mlp") or F == "F5_pca" or IMBALANCE == "smote"   # standardisation utile ou obligatoire
    return Pipeline([("impute", SimpleImputer(strategy="median")),   # NaN et ex-inf remplacés par la médiane du train
                     ("scale", StandardScaler() if need_scale else "passthrough"),   # standardisation si nécessaire
                     ("balance", make_sampler(model, seed)),         # rééquilibrage (fit seulement)
                     ("select", make_selector(F, seed, n_cols)),     # sélection ou ACP
                     ("model", make_model(model, params, seed))])    # modèle

def columns_for(F, version, X):                                      # colonnes d'entrée selon le régime
    if F == "F4_aligned":                                            # régime aligné
        return [ALIGNED[n][version] for n in common if ALIGNED[n][version] in X.columns]   # nom réel de chaque notion commune dans cette version
    return list(X.columns)                                           # sinon toutes les features

SEL_CACHED = ("F1_mi", "F2_embedded", "F3_rfe")                     # régimes dont la sélection est calculée une seule fois
SEL_FILE = OUT / "results" / "selections.json"                       # cache des sélections (reprise possible)
SEL_CACHE = json.loads(SEL_FILE.read_text()) if SEL_FILE.exists() else {}   # sélections déjà calculées

def selected_columns(version, F, seed, X_tr, y_tr):                  # colonnes retenues par F1, F2 ou F3, sur le train seulement
    # La sélection ne dépend pas des hyperparamètres du modèle : la refaire à chaque essai ne changerait rien,
    # mais multiplierait le temps par N_TRIALS et par le nombre de modèles.
    key = f"{version}|{F}|{seed}|{TASK}|{SPLIT_MODE}|{IMBALANCE}|{K_FEATURES}|{len(X_tr)}|{X_tr.shape[1]}"   # identifiant
    if PROTO[version] != "3way-sc":                                  # données modifiées depuis les premiers résultats (3.1)
        key += f"|{PROTO[version]}"                                  # sélection recalculée pour ces données
    if key not in SEL_CACHE:                                         # pas encore calculée
        Xs, ys = X_tr, y_tr                                          # train complet...
        if len(Xs) > SEL_MAX_ROWS:                                   # ...ou sous-échantillon stratifié s'il est grand
            Xs, _, ys, _ = train_test_split(Xs, ys, train_size=SEL_MAX_ROWS, stratify=ys, random_state=seed)
        sel = Pipeline([("impute", SimpleImputer(strategy="median")),   # imputation ajustée sur le train
                        ("balance", make_sampler("rf", seed)),       # même traitement du déséquilibre que les modèles d'arbres
                        ("select", make_selector(F, seed, X_tr.shape[1]))]).fit(Xs, ys)   # sélection
        SEL_CACHE[key] = list(np.array(X_tr.columns)[sel.named_steps["select"].get_support()])   # colonnes retenues
        SEL_FILE.write_text(json.dumps(SEL_CACHE))                   # sauvegarde immédiate
    return SEL_CACHE[key]                                            # liste des colonnes

def prepare_columns(F, version, X, y_enc, tr, seed):                 # colonnes d'entrée et régime à passer au pipeline
    cols = columns_for(F, version, X)                                # toutes, ou les alignées pour F4
    if F in SEL_CACHED:                                              # sélection précalculée
        return selected_columns(version, F, seed, X.iloc[tr][cols], y_enc[tr]), "F0_all"   # pipeline sans étape de sélection
    return cols, F                                                   # sinon : sélection (ou ACP) dans le pipeline

def three_way_split(y, meta, seed):                                  # indices train / validation / test
    y = np.asarray(y)                                                # cible en tableau
    idx = np.arange(len(y))                                          # indices des lignes
    groups = meta["source_file"].to_numpy()                          # fichier de capture de chaque ligne
    if SPLIT_MODE == "group" and len(np.unique(groups)) >= 6:        # découpage par capture
        g1 = StratifiedGroupKFold(n_splits=int(round(1 / TEST_SIZE)), shuffle=True, random_state=seed)   # isole le test
        trva, te = next(g1.split(idx, y, groups))                    # train+val / test
        g2 = StratifiedGroupKFold(n_splits=int(round((1 - TEST_SIZE) / VAL_SIZE)), shuffle=True, random_state=seed)   # isole la validation
        a, b = next(g2.split(trva, y[trva], groups[trva]))           # train / val
        return trva[a], trva[b], te                                  # trois parties sans capture partagée
    trva, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=seed)   # 15 % de test, stratifié
    tr, va = train_test_split(trva, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=y[trva], random_state=seed)   # 15 % du total en validation
    return tr, va, te                                                # 70 / 15 / 15

def tune(model, F, X_tr, y_tr, X_va, y_va, seed, sampler_kind, study_name):   # recherche d'hyperparamètres
    if len(X_tr) > HPO_MAX_ROWS:                                     # train trop grand pour la recherche
        X_tr, _, y_tr, _ = train_test_split(X_tr, y_tr, train_size=HPO_MAX_ROWS, stratify=y_tr, random_state=seed)   # sous-échantillon stratifié
    sampler = (optuna.samplers.RandomSampler(seed=seed) if sampler_kind == "random"   # H1 : aléatoire
               else optuna.samplers.TPESampler(seed=seed, n_startup_trials=max(1, N_TRIALS // 4)))   # H2 : TPE, 1/4 du budget en exploration
    storage = f"sqlite:///{(OUT / 'results' / 'optuna.db').resolve()}"   # base où les essais sont conservés (reprise possible)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=study_name,   # étude Optuna
                                storage=storage, load_if_exists=True)   # reprise si elle existe déjà
    def objective(trial):                                            # un essai
        pipe = make_pipeline(model, F, suggest(trial, model), seed, X_tr.shape[1])   # pipeline avec les paramètres proposés
        pipe.fit(X_tr, y_tr)                                         # ajusté sur le train
        return f1_score(y_va, pipe.predict(X_va), average="macro")   # jugé sur la validation
    remaining = N_TRIALS - len([t for t in study.trials if t.state.is_finished()])   # essais restants
    if remaining > 0:                                                # s'il en reste
        study.optimize(objective, n_trials=remaining)                # on les lance
    return suggest(optuna.trial.FixedTrial(study.best_params), model), study.best_params   # meilleurs paramètres (format modèle, brut)

# ## 8. Boucle expérimentale factorielle
#
# Chaque exécution est identifiée par `(version, F, H, model, seed)` et ajoutée à `results/runs.csv` dès qu'elle se termine. Relancer la cellule **saute** ce qui est déjà fait : on peut interrompre et reprendre, ou découper le travail avec `RUN_VERSIONS` / `RUN_MODELS`.
#
# Mesures enregistrées : Macro-F1 (principale), MCC, exactitude équilibrée, rappel par famille, temps d'entraînement, latence d'inférence, nombre de features, features retenues, hyperparamètres retenus.

# **Étape 8.1 — Lancer le plan factoriel.**
# *Ce que fait la cellule :* pour chaque (version, F, H, modèle, graine) : découpage 3 voies, réglage sur la validation si H1/H2, score de validation, ré-entraînement sur train + validation, une seule évaluation sur le test. Chaque résultat est ajouté à `runs.csv` dès qu'il est prêt.
# *Pourquoi :* le plan est apparié (même découpage pour toutes les configurations d'une graine), ce qui rend les comparaisons plus puissantes.
# *Pratique :* interrompez quand vous voulez ; relancer reprend où vous en étiez. Découpez avec `RUN_VERSIONS` et `RUN_MODELS`.

# ============================================================================
# Cellule 49
# ============================================================================
# 8.1 Exécution (reprenable)
RUN_VERSIONS = ARGS.run_versions.split(",") if ARGS.run_versions else V   # versions à traiter (découpable, ex. ["A1"])
RUN_MODELS = ARGS.run_models.split(",") if ARGS.run_models else MODELS   # modèles à traiter (ex. ["lgbm"] pour estimer la durée)
RESULTS = OUT / "results" / "runs.csv"                               # fichier des résultats, complété au fil de l'eau
KEY = ["version", "F", "H", "model", "seed"]                         # identifiant d'une exécution

done = set()                                                         # exécutions déjà faites
if RESULTS.exists():                                                 # résultats précédents
    prev = pd.read_csv(RESULTS)                                      # lecture
    if "imbalance" in prev.columns:                                  # format actuel
        prev = prev[(prev.task == TASK) & (prev.split == SPLIT_MODE) & (prev.protocol == prev.version.map(PROTO)) & (prev.imbalance == IMBALANCE)]   # même configuration seulement
        done = set(map(tuple, prev[KEY].astype(str).values))         # identifiants déjà faits

def run_one(version, F, H, model, seed):                             # une exécution complète
    X, y, meta = DATA[version]                                       # données de la version
    le = LabelEncoder().fit(y)                                       # codage des familles en entiers
    y_enc = le.transform(y)                                          # cible codée
    tr, va, te = three_way_split(y_enc, meta, seed)                  # découpage 70 / 15 / 15
    cols, Fp = prepare_columns(F, version, X, y_enc, tr, seed)       # colonnes d'entrée (sélection F1-F3 faite une fois, sur le train)
    X_tr, X_va, X_te = X.iloc[tr][cols], X.iloc[va][cols], X.iloc[te][cols]   # trois parties
    y_tr, y_va, y_te = y_enc[tr], y_enc[va], y_enc[te]               # cibles correspondantes
    best_raw = {}                                                    # paramètres retenus (format brut)
    if H == "H0_default":                                            # défauts de la librairie
        params = {}                                                  # aucun réglage
    else:                                                            # H1 ou H2
        name = f"{version}|{F}|{H}|{model}|{seed}|{TASK}|{SPLIT_MODE}|{PROTO[version]}-{IMBALANCE}"   # nom unique de l'étude Optuna (protocole de la version, 3.1)
        params, best_raw = tune(model, Fp, X_tr, y_tr, X_va, y_va, seed, "random" if H == "H1_random" else "tpe", name)   # réglage sur la validation
    pipe = make_pipeline(model, Fp, params, seed, len(cols)).fit(X_tr, y_tr)   # 1) ajusté sur train
    val_f1 = f1_score(y_va, pipe.predict(X_va), average="macro")     # score de validation (pour l'écart val/test)
    if REFIT_ON_TRAIN_VAL:                                           # 2) modèle final
        X_fit, y_fit = pd.concat([X_tr, X_va]), np.concatenate([y_tr, y_va])   # train + validation
        pipe = make_pipeline(model, Fp, params, seed, len(cols))      # pipeline neuf
        t0 = time.perf_counter(); pipe.fit(X_fit, y_fit); fit_s = time.perf_counter() - t0   # ajustement chronométré
    else:                                                            # sans ré-entraînement
        X_fit = X_tr                                                 # train seul
        t0 = time.perf_counter(); pipe = make_pipeline(model, Fp, params, seed, len(cols)).fit(X_tr, y_tr); fit_s = time.perf_counter() - t0   # chronométré
    t0 = time.perf_counter(); pred = pipe.predict(X_te); inf_us = 1e6 * (time.perf_counter() - t0) / len(X_te)   # prédiction sur le test, latence par ligne
    sel = pipe.named_steps["select"]                                 # étape de sélection ajustée
    if F in SEL_CACHED:                                              # sélection précalculée
        kept = cols                                                  # colonnes retenues
    elif F == "F5_pca":                                                # ACP
        kept = [f"PC{i + 1}" for i in range(sel.n_components_)]      # composantes gardées
    else:                                                            # sélection
        kept = list(np.array(cols)[sel.get_support()]) if hasattr(sel, "get_support") else cols   # features gardées
    rec = recall_score(y_te, pred, average=None, labels=np.arange(len(le.classes_)), zero_division=0)   # rappel par famille
    return dict(version=version, F=F, H=H, model=model, seed=seed, task=TASK, split=SPLIT_MODE,   # identifiants
                protocol=PROTO[version], imbalance=IMBALANCE, n_train=len(tr), n_val=len(va), n_test=len(te), n_fit=len(X_fit), n_features=len(kept),   # tailles
                val_macro_f1=val_f1, macro_f1=f1_score(y_te, pred, average="macro"),   # Macro-F1 validation et test
                mcc=matthews_corrcoef(y_te, pred),                   # coefficient de Matthews
                bal_acc=balanced_accuracy_score(y_te, pred),         # exactitude équilibrée
                recall_per_class=json.dumps(dict(zip(map(str, le.classes_), np.round(rec, 4)))),   # rappel par famille
                fit_s=round(fit_s, 3), infer_us=round(inf_us, 3),    # coûts
                selected=json.dumps(kept), params=json.dumps(best_raw, default=str))   # features et paramètres retenus

grid = [(v, F, H, m, s) for v in RUN_VERSIONS for m in RUN_MODELS for F in F_REGIMES for H in H_REGIMES for s in SEEDS]   # plan factoriel complet
todo = [] if ARGS.analyse_only else [g for g in grid if tuple(map(str, g)) not in done]   # ce qui reste à faire (rien en --analyse-only)
print(f"{len(grid)} runs planned, {len(todo)} to do")        # bilan

t_start = time.time()                                                # début du chronomètre
for i, g in enumerate(todo, 1):                                      # pour chaque exécution restante
    row = run_one(*g)                                                # exécution
    pd.DataFrame([row]).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)   # ajout immédiat au fichier
    if i % 20 == 0 or i == len(todo):                                # toutes les 20 exécutions
        print(f"  {i}/{len(todo)}  {g}  macroF1={row['macro_f1']:.4f}  ({time.time() - t_start:.0f}s)")   # avancement

runs = pd.read_csv(RESULTS)                                          # tous les résultats
runs = runs[(runs.task == TASK) & (runs.split == SPLIT_MODE) & (runs.protocol == runs.version.map(PROTO)) & (runs.imbalance == IMBALANCE)]   # configuration actuelle
gap = (runs["val_macro_f1"] - runs["macro_f1"]).describe()           # écart validation - test
print(f"Validation - test gap (Macro-F1): mean {gap['mean']:+.4f}, SD {gap['std']:.4f} "   # contrôle du sur-ajustement
      "(a systematically positive gap signals overfitting to validation)")
print(runs.shape)                                                    # nombre d'exécutions
show(runs.head())                                                          # aperçu

# ## 9. QR1 — Effet de version
#
# À protocole identique, quel écart sépare les versions, paire par paire ? On compare la configuration de référence (F0, H0) et la meilleure configuration de chaque modèle. Les données diffèrent d'une version à l'autre, donc la comparaison n'est pas appariée : pour chaque paire, écart moyen, intervalle de confiance bootstrap de cet écart et delta de Cliff. Le test de Mann-Whitney corrigé par Holm est donné pour mémoire : avec 5 graines il ne peut pas conclure (sa plus petite p possible est affichée).

# **Étape 9.1 — QR1 : effet de version.**
# *Ce que fait la cellule :* pour chaque version, score à la configuration de référence (F0, H0) avec intervalle bootstrap, et meilleure configuration **choisie sur la validation** (comme en 9.2) ; pour chaque paire, écart, intervalle bootstrap de l'écart, delta de Cliff, et test de Mann-Whitney corrigé par Holm avec son plancher.
# *Pourquoi :* les données diffèrent entre versions, la comparaison n'est donc pas appariée.
# *Sorties :* `T4_QR1_effet_version.csv`, `T4a_QR1_ecarts_paires.csv`.

# ============================================================================
# Cellule 52
# ============================================================================
# 9.1 Effet de version
from math import comb                                                # nombre de combinaisons (plus petite p possible)
from scipy import stats                                              # tests statistiques
from statsmodels.stats.multitest import multipletests                # correction des comparaisons multiples

def boot_ci(x, n=2000, seed=0):                                      # intervalle de confiance bootstrap à 95 % de la moyenne
    x = np.asarray(x)                                                # valeurs
    if len(x) < 2: return (np.nan, np.nan)                           # impossible avec moins de 2 valeurs
    rng = np.random.default_rng(seed)                                # hasard reproductible
    m = rng.choice(x, size=(n, len(x))).mean(axis=1)                 # n moyennes rééchantillonnées
    return tuple(np.percentile(m, [2.5, 97.5]))                      # bornes 2,5 % et 97,5 %

def boot_diff_ci(xa, xb, n=5000, seed=0):                            # IC bootstrap à 95 % de l'écart de deux moyennes (échantillons indépendants)
    xa, xb = np.asarray(xa), np.asarray(xb)                          # valeurs des deux versions
    if len(xa) < 2 or len(xb) < 2: return (np.nan, np.nan)           # impossible avec moins de 2 valeurs
    rng = np.random.default_rng(seed)                                # hasard reproductible
    d = rng.choice(xa, size=(n, len(xa))).mean(axis=1) - rng.choice(xb, size=(n, len(xb))).mean(axis=1)   # écarts rééchantillonnés
    return tuple(np.percentile(d, [2.5, 97.5]))                      # bornes 2,5 % et 97,5 %

def cliffs_delta(xa, xb):                                            # taille d'effet non paramétrique : P(a > b) - P(a < b), entre -1 et 1
    xa, xb = np.asarray(xa)[:, None], np.asarray(xb)[None, :]        # toutes les paires (a, b)
    return float((xa > xb).mean() - (xa < xb).mean())                # 1 = toutes les graines de a dépassent toutes celles de b

def mw_p_min(na, nb):                                                # plus petite p bilatérale que Mann-Whitney exact peut donner
    return 2 / comb(na + nb, na)                                     # 2 / C(na + nb, na) : 0,0079 pour 5 contre 5

rows, pair_rows = [], []                                             # résultats par version et par paire
for model in MODELS:                                                 # pour chaque modèle
    base = runs[(runs.model == model) & (runs.F == "F0_all") & (runs.H == "H0_default")]   # configuration de référence
    cfg_mean = runs[runs.model == model].groupby(["version", "F", "H"])[["val_macro_f1", "macro_f1"]].mean()   # moyennes par configuration
    for v in V:                                                      # pour chaque version
        if v not in cfg_mean.index.get_level_values(0): continue     # version non exécutée
        bv = base[base.version == v]["macro_f1"]                     # scores de référence
        best_cfg = cfg_mean.loc[v]["val_macro_f1"].idxmax()          # meilleure configuration, choisie sur la VALIDATION (comme en 9.2)
        lo, hi = boot_ci(bv)                                         # intervalle de confiance
        rows.append(dict(model=model, version=v, F0H0_mean=bv.mean(), F0H0_ci_low=lo, F0H0_ci_high=hi,   # référence
                         best_config=f"{best_cfg[0]} + {best_cfg[1]}",                                  # configuration retenue
                         best_val_mean=cfg_mean.loc[v].loc[best_cfg, "val_macro_f1"],                   # son score de validation
                         best_mean=cfg_mean.loc[v].loc[best_cfg, "macro_f1"]))                          # son score de test (non utilisé pour choisir)
    for a, b in PAIRS:                                               # pour chaque paire de versions
        xa, xb = base[base.version == a]["macro_f1"], base[base.version == b]["macro_f1"]   # scores de référence
        ok = len(xa) > 1 and len(xb) > 1                             # assez de graines des deux côtés
        lo, hi = boot_diff_ci(xa, xb)                                # intervalle de l'écart
        pair_rows.append(dict(model=model, pair=f"{a}-{b}", gap_F0H0=xa.mean() - xb.mean(), gap_ci_low=lo, gap_ci_high=hi,   # écart et intervalle
                              delta_cliff=cliffs_delta(xa, xb) if ok else np.nan,                       # taille d'effet
                              mannwhitney_p=stats.mannwhitneyu(xa, xb).pvalue if ok else np.nan,        # test non apparié (données différentes)
                              p_min_possible=mw_p_min(len(xa), len(xb)) if ok else np.nan))             # plancher du test avec ce nombre de graines

qr1 = pd.DataFrame(rows)                                             # tableau par version
qr1_pairs = pd.DataFrame(pair_rows)                                  # tableau par paire
m = qr1_pairs.mannwhitney_p.notna()                                  # tests valides
if m.any():                                                          # correction de Holm sur toutes les paires et modèles
    qr1_pairs.loc[m, "p_holm"] = multipletests(qr1_pairs.loc[m, "mannwhitney_p"], method="holm")[1]   # p corrigées
    qr1_pairs.loc[m, "p_holm_min_possible"] = np.minimum(1, qr1_pairs.loc[m, "p_min_possible"] * m.sum())   # plancher après Holm
qr1.to_csv(OUT / "tables" / "T4_QR1_version_effect.csv", index=False)  # pour l'article
qr1_pairs.to_csv(OUT / "tables" / "T4a_QR1_pairwise_gaps.csv", index=False)   # pour l'article
display(qr1.round(4)); display(qr1_pairs.round(4))                   # affichage
if m.any():                                                          # lecture des tests
    pmin, pholm = qr1_pairs.loc[m, "p_min_possible"].min(), qr1_pairs.loc[m, "p_holm_min_possible"].min()   # planchers
    print(f"With {len(SEEDS)} seeds per version, Mann-Whitney cannot go below p = {pmin:.4f}, i.e. {pholm:.3f} after Holm over "
          f"{int(m.sum())} comparisons" + (": it cannot conclude at 5%, whatever the gap." if pholm > 0.05 else "."))   # limite du test
print("Report: the gap, its bootstrap interval and Cliff's delta (1 = every seed of one version beats every seed of the other).")
print("Limit: seeds vary the split and model initialisation, not the sample of each version (drawn once, GLOBAL_SEED).")


# **Étape 9.2 — Matrices de confusion et rapport par classe (repris du notebook de master).**
# *Ce que fait la cellule :* pour chaque version, rejoue la configuration au meilleur Macro-F1 de validation, puis affiche la matrice de confusion normalisée et la précision, le rappel et le F1 de chaque famille sur le test.
# *Pourquoi :* la Macro-F1 seule ne dit pas quelles familles se confondent. Attention : dans le périmètre commun (16 attaques), une seule paire DDoS / DoS de même type subsiste (HTTP_Flood). Le plafond dû à la confusion DDoS / DoS, observé dans le notebook de master sur les 34 attaques, n'apparaît donc presque plus ici ; les confusions restantes opposent surtout Benign aux familles peu volumineuses (voir 13.3).
# *Sorties :* `T4b_confusion_<version>.csv`, `T4c_rapport_par_classe.csv`, figure 5.

# ============================================================================
# Cellule 54
# ============================================================================
# 9.2 Matrices de confusion et rapport par classe (repris du notebook de master)
# Pour chaque version : configuration (modèle, F, H) au meilleur Macro-F1 de VALIDATION moyen, rejouée sur la graine la plus
# petite avec ses paramètres retenus. Le test n'a servi à rien choisir. Montre quelles familles se confondent (ex. DDoS / DoS).
from sklearn.metrics import confusion_matrix, classification_report   # matrice de confusion, rapport par classe

conf, reports = {}, []                                               # matrices et rapports
for v in [v for v in V if v in set(runs.version)]:                   # pour chaque version exécutée
    sub = runs[runs.version == v]                                    # exécutions de la version
    model, F, H = sub.groupby(["model", "F", "H"])["val_macro_f1"].mean().idxmax()   # meilleure configuration sur la validation
    r0 = sub[(sub.model == model) & (sub.F == F) & (sub.H == H)].sort_values("seed").iloc[0]   # première graine de cette configuration
    seed = int(r0.seed)                                              # graine
    raw = json.loads(r0.params) if isinstance(r0.params, str) else {}   # paramètres retenus (format brut)
    params = suggest(optuna.trial.FixedTrial(raw), model) if raw else {}   # format modèle (vide pour H0)
    X, y, meta = DATA[v]                                             # données
    le = LabelEncoder().fit(y); y_enc = le.transform(y)              # codage de la cible
    tr, va, te = three_way_split(y_enc, meta, seed)                  # même découpage que dans la boucle
    cols, Fp = prepare_columns(F, v, X, y_enc, tr, seed)             # mêmes colonnes que dans la boucle
    fit_idx = np.concatenate([tr, va]) if REFIT_ON_TRAIN_VAL else tr  # lignes d'ajustement
    pipe = make_pipeline(model, Fp, params, seed, len(cols)).fit(X.iloc[fit_idx][cols], y_enc[fit_idx])   # modèle final
    pred = pipe.predict(X.iloc[te][cols])                            # prédictions sur le test
    labels = np.arange(len(le.classes_))                             # toutes les familles
    cm = confusion_matrix(y_enc[te], pred, labels=labels, normalize="true")   # matrice normalisée par ligne (rappel)
    conf[v] = (f"{model} + {F} + {H} (seed {seed})", le.classes_, cm)   # gardée pour la figure
    pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(OUT / "tables" / f"T4b_confusion_{v}.csv")   # tableau
    rep = pd.DataFrame(classification_report(y_enc[te], pred, labels=labels, target_names=le.classes_,   # précision, rappel, F1...
                                             output_dict=True, zero_division=0)).T   # ...par famille
    rep.insert(0, "version", v); rep.insert(1, "configuration", conf[v][0])   # contexte
    reports.append(rep)                                              # ajout
report_tbl = pd.concat(reports)                                      # rapports de toutes les versions
report_tbl.to_csv(OUT / "tables" / "T4c_per_class_report.csv")     # tableau pour l'article
display(report_tbl.round(3))                                         # affichage

if HAS_MPL and conf:                                                 # figure 5 : un panneau par version
    fig, axes = plt.subplots(1, len(conf), figsize=(5.6 * len(conf), 4.8), gridspec_kw={"wspace": 0.45})   # panneaux espacés
    for k, (ax, v) in enumerate(zip(np.atleast_1d(axes), conf)):     # pour chaque version
        title, classes, cm = conf[v]                                 # matrice et légende
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)             # carte de chaleur
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right"); ax.set_yticks(range(len(classes)), classes)   # familles
        for i in range(len(classes)):                                # annotation de chaque case
            for j in range(len(classes)):                            # en pourcentage de la vraie classe
                ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center", va="center", fontsize=7,   # valeur
                        color="white" if cm[i, j] > 0.5 else "black")   # lisible sur fond foncé
        ax.set_xlabel("Predicted family"); ax.set_title(f"{v}: {title}", fontsize=9)   # axe et titre
        if k == 0: ax.set_ylabel("True family")                    # libellé vertical une seule fois (évite le chevauchement)
    fig.colorbar(im, ax=axes, shrink=0.8, label="share of the true family")   # échelle
    save(fig, "fig5_confusion")                                      # enregistrement

# ## 10. QR2 — Features ou hyperparamètres ?
#
# Trois lectures complémentaires.
#
# **Effets bruts, appariés par graine** (même découpage) :
#
# - effet features = perf(F_k, H0) − perf(F0, H0)
# - tunability = perf(F0, H2) − perf(F0, H0)
# - synergie = perf(F_k, H2) − perf(F0, H0) − effet features − tunability
#
# F0 contient toutes les features : l'« effet features » d'un régime de sélection mesure donc ce que **coûte** la réduction à k features (il est presque toujours négatif), pas un gain. La question devient : ce coût dépasse-t-il ce que le réglage rapporte ?
#
# **Décomposition de variance** : ANOVA sur la Macro-F1 avec version, F, H, leurs interactions et le modèle. On rapporte la **part de la variance totale** de chaque terme (η² classique, 10.2b) ; l'η² partiel de 10.2 dépend de ce que le modèle d'ANOVA laisse dans le résidu et ne se lit pas comme une part. Les termes V×F et V×H disent si la réponse change d'une version à l'autre.
#
# **Tests** : Friedman sur les configurations F×H (blocs = modèle × graine), puis Wilcoxon apparié contre (F0, H0) avec correction de Holm.

# **Étape 10.1 — QR2 : effets bruts.**
# *Ce que fait la cellule :* calcule, graine par graine, l'effet des features, la tunability, l'effet joint et la synergie, en points de Macro-F1.
# *Pourquoi :* c'est la lecture la plus directe de « features ou hyperparamètres ? ».
# *Sortie :* `T5_QR2_effets_bruts.csv`.

# ============================================================================
# Cellule 57
# ============================================================================
# 10.1 Effets bruts appariés
piv = runs.pivot_table(index=["version", "model", "seed"], columns=["F", "H"], values="macro_f1")   # une ligne par (version, modèle, graine)
eff_rows = []                                                        # résultats
for F in [f for f in F_REGIMES if f != "F0_all"]:                    # pour chaque régime de sélection
    fe = piv[(F, "H0_default")] - piv[("F0_all", "H0_default")]      # effet des features (à réglage par défaut)
    tu = piv[("F0_all", "H2_tpe")] - piv[("F0_all", "H0_default")]   # tunability (toutes features)
    joint = piv[(F, "H2_tpe")] - piv[("F0_all", "H0_default")]       # effet des deux ensemble
    syn = joint - fe - tu                                            # synergie (ce qui n'est pas additif)
    d = pd.DataFrame({"feature_effect": fe, "tunability": tu, "joint_effect": joint, "synergy": syn})   # tableau
    d["F"] = F                                                       # régime concerné
    eff_rows.append(d.reset_index())                                 # ajout
effects = pd.concat(eff_rows)                                        # tous les régimes
effects_summary = effects.groupby(["version", "model", "F"])[["feature_effect", "tunability", "joint_effect", "synergy"]].mean()   # moyenne sur les graines
effects_summary.to_csv(OUT / "tables" / "T5_QR2_raw_effects.csv")   # pour l'article
show((effects_summary * 100).round(2))                                     # affichage en points de Macro-F1

# **Étape 10.2 — QR2 : décomposition de variance.**
# *Ce que fait la cellule :* ANOVA de la Macro-F1 avec version, F, H, interactions et modèle ; η² partiel de chaque terme ; même ANOVA sans F4 ; ANOVA F × H par version et modèle.
# *Pourquoi :* le η² partiel compare la variance d'un facteur à celle du résidu. Il ne donne pas une part de la variance totale et change avec le modèle d'ANOVA : ici le résidu contient les interactions du modèle (surtout V×M). Voir 10.2b pour les parts de variance. Les termes V×F et V×H disent si la réponse dépend de la version.
# *Sorties :* `T6`, `T6b`, `T7`.

# ============================================================================
# Cellule 59
# ============================================================================
# 10.2 ANOVA et eta² partiel
import statsmodels.formula.api as smf                                # modèles linéaires par formule
from statsmodels.stats.anova import anova_lm                         # table d'ANOVA

def partial_eta2(aov):                                               # ajoute l'eta² partiel à une table d'ANOVA
    ss_res = aov.loc["Residual", "sum_sq"]                           # variance résiduelle
    out = aov.drop(index="Residual").copy()                          # termes du modèle
    out["eta2_partial"] = out["sum_sq"] / (out["sum_sq"] + ss_res)   # part de variance expliquée par chaque terme
    return out                                                       # table complétée

d = runs.rename(columns={"version": "V", "model": "M"})              # noms courts pour les formules
aov_global = partial_eta2(anova_lm(smf.ols("macro_f1 ~ C(V) * C(F) * C(H) + C(M)", data=d).fit(), typ=2))   # version, features, réglage, interactions, modèle
aov_global.to_csv(OUT / "tables" / "T6_QR2_global_anova.csv")       # pour l'article
print("ANOVA globale")                                               # titre
display(aov_global.round(4))                                         # affichage

# F4 est un sous-ensemble contraint (servant à QR4) : sa perte peut gonfler à elle seule l'effet F. Contrôle sans F4.
d_noF4 = d[d.F != "F4_aligned"]                                      # sans F4
aov_noF4 = partial_eta2(anova_lm(smf.ols("macro_f1 ~ C(V) * C(F) * C(H) + C(M)", data=d_noF4).fit(), typ=2))   # même modèle
aov_noF4.to_csv(OUT / "tables" / "T6b_QR2_anova_without_F4.csv")        # pour l'article
print("Global ANOVA without F4 (robustness)")                          # titre
display(aov_noF4.round(4))                                           # affichage

per = []                                                             # ANOVA par version et modèle
for (v, m), g in d.groupby(["V", "M"]):                              # pour chaque couple
    if g["seed"].nunique() < 2: continue                             # il faut au moins 2 graines
    a = partial_eta2(anova_lm(smf.ols("macro_f1 ~ C(F) * C(H)", data=g).fit(), typ=2))   # features x réglage
    per.append(a["eta2_partial"].rename((v, m)))                     # eta² gardés
eta_per = pd.DataFrame(per)                                          # tableau
eta_per.index = pd.MultiIndex.from_tuples(eta_per.index, names=["version", "model"])   # index lisible
eta_per.to_csv(OUT / "tables" / "T7_QR2_eta2_by_version_model.csv")   # pour l'article
print("Partial eta² by version and model")                          # titre
show(eta_per.round(3))                                                     # affichage

# **Étape 10.2b — QR2 : parts de la variance totale.**
# *Ce que fait la cellule :* refait l'ANOVA avec toutes les interactions d'ordre 2 (dont celles du modèle) et calcule, pour chaque terme, la part de la variance totale de la Macro-F1 (η² classique) et l'ω² ; compare l'η² partiel obtenu avec les deux modèles d'ANOVA ; donne l'η² classique de F et de H par version et modèle.
# *Pourquoi :* les parts de variance s'additionnent à 1 et ne dépendent pas du modèle d'ANOVA choisi (plan équilibré), contrairement à l'η² partiel. Ce sont elles qui répondent à « qu'est-ce qui fait varier la Macro-F1 ? ».
# *Sorties :* `T6c`, `T6d`, `T7b` ; elles alimentent la figure 1.

# ============================================================================
# Cellule 61
# ============================================================================
# 10.2b Parts de la variance totale (eta² classique) et sensibilité de l'eta² partiel au modèle d'ANOVA
def eta2_table(formula, data):                                       # ANOVA + trois tailles d'effet par terme
    aov = anova_lm(smf.ols(formula, data=data).fit(), typ=2)         # table d'ANOVA (type II)
    ss_res, df_res = aov.loc["Residual", "sum_sq"], aov.loc["Residual", "df"]   # variance résiduelle et ses degrés de liberté
    ss_tot = float(((data["macro_f1"] - data["macro_f1"].mean()) ** 2).sum())   # variance totale de la Macro-F1
    out = aov.copy()                                                 # table complétée
    out["eta2"] = out["sum_sq"] / ss_tot                             # part de la variance TOTALE (les parts s'additionnent à 1 si le plan est équilibré)
    out["omega2"] = (out["sum_sq"] - out["df"] * ss_res / df_res) / (ss_tot + ss_res / df_res)   # même idée, moins biaisée
    out["eta2_partial"] = out["sum_sq"] / (out["sum_sq"] + ss_res)   # dépend de ce qui reste dans le résidu, donc du modèle choisi
    out.loc["Residual", ["omega2", "eta2_partial"]] = np.nan         # sans objet pour le résidu
    return out                                                       # table

# Modèle complet à deux facteurs : le modèle de 10.2 laisse les interactions du modèle (V×M, F×M, H×M) dans le résidu
aov_full = eta2_table("macro_f1 ~ (C(V) + C(F) + C(H) + C(M)) ** 2", d)   # tous les effets principaux et interactions d'ordre 2
aov_full.to_csv(OUT / "tables" / "T6c_QR2_variance_shares.csv")    # pour l'article
print("Shares of total Macro-F1 variance (model with all two-way interactions)")   # titre
display(aov_full[["sum_sq", "df", "F", "PR(>F)", "eta2", "omega2", "eta2_partial"]].sort_values("eta2", ascending=False).round(4))   # affichage

sens = pd.DataFrame({"eta2 (share of total)": aov_full["eta2"],       # ne dépend pas du modèle d'ANOVA
                     "partial eta2, model of 10.2": aov_global["eta2_partial"],   # V*F*H + M
                     "partial eta2, model with interactions": aov_full["eta2_partial"]}).loc[["C(V)", "C(M)", "C(F)", "C(H)"]]   # effets principaux
sens.to_csv(OUT / "tables" / "T6d_QR2_partial_eta2_sensitivity.csv")  # pour l'article
display(sens.round(4))                                               # affichage
ratio_FH = aov_full.loc["C(F)", "sum_sq"] / aov_full.loc["C(H)", "sum_sq"]   # rapport des variances expliquées par F et par H
print(f"The F / H ratio of explained variance is {ratio_FH:.1f} in both models; partial eta², however, changes with the model. "
      "Report eta² (share of total) or this ratio, not partial eta² alone.")

per_cls = []                                                         # eta² classique par version et modèle (parts qui s'additionnent à 1)
for (v, m), g in d.groupby(["V", "M"]):                              # pour chaque couple
    if g["seed"].nunique() < 2: continue                             # il faut au moins 2 graines
    a = eta2_table("macro_f1 ~ C(F) * C(H)", g)                      # features x réglage
    per_cls.append(a["eta2"].rename((v, m)))                         # parts gardées (résidu compris)
eta_cls = pd.DataFrame(per_cls)                                      # tableau
eta_cls.index = pd.MultiIndex.from_tuples(eta_cls.index, names=["version", "model"])   # index lisible
eta_cls.to_csv(OUT / "tables" / "T7b_QR2_classical_eta2_by_version_model.csv")   # pour l'article
print("Classical eta² by version and model (each row sums to 1)")   # titre
show(eta_cls.round(3))                                                     # affichage

# **Étape 10.3 — QR2 : tests statistiques.**
# *Ce que fait la cellule :* test de Friedman sur toutes les configurations F × H (blocs = modèle × graine), puis Wilcoxon apparié de chaque configuration contre (F0, H0), corrigé par Holm.
# *Pourquoi :* tests non paramétriques, appariés, avec correction des comparaisons multiples.
# *Sortie :* `T8`.

# ============================================================================
# Cellule 63
# ============================================================================
# 10.3 Friedman + Wilcoxon/Holm contre la référence (F0, H0)
from statsmodels.stats.multitest import multipletests                # correction des comparaisons multiples

test_rows = []                                                       # résultats
for v in [v for v in V if v in piv.index.get_level_values(0)]:     # pour chaque version exécutée
    pv = piv.loc[v]                                                  # scores (modèle x graine) x configuration
    blocks = pv.dropna()                                             # blocs complets
    if len(blocks) >= 3:                                             # assez de blocs
        fr = stats.friedmanchisquare(*[blocks[c] for c in blocks.columns])   # toutes les configurations diffèrent-elles ?
        print(f"[{v}] Friedman chi2={fr.statistic:.2f}, p={fr.pvalue:.3g}, {len(blocks)} blocs")   # résultat
    ref = blocks[("F0_all", "H0_default")]                           # référence
    for c in blocks.columns:                                         # pour chaque configuration
        if c == ("F0_all", "H0_default"): continue                   # sauf la référence
        diff = blocks[c] - ref                                       # écart apparié
        p = stats.wilcoxon(diff).pvalue if (diff != 0).any() and len(diff) >= 3 else np.nan   # test de Wilcoxon
        test_rows.append(dict(version=v, F=c[0], H=c[1], delta_mean_pts=100 * diff.mean(), p_raw=p))   # écart et p
tests = pd.DataFrame(test_rows)                                      # tableau
for v in V:                                                          # correction par version
    m = (tests.version == v) & tests.p_raw.notna()                  # tests valides
    if m.any():                                                      # s'il y en a
        tests.loc[m, "p_holm"] = multipletests(tests.loc[m, "p_raw"], method="holm")[1]   # p corrigées (Holm)
tests.to_csv(OUT / "tables" / "T8_QR2_tests_vs_reference.csv", index=False)   # pour l'article
show(tests.sort_values(["version", "delta_mean_pts"], ascending=[True, False]).round(4))   # affichage trié

# ## 11. Importance des hyperparamètres (fANOVA)
#
# Pour chaque étude Optuna (régime H2), l'ANOVA fonctionnelle estime quelle part de la variance de la Macro-F1 interne vient de chaque hyperparamètre. On moyenne ensuite par version et modèle. Avec un petit budget d'essais (mode démo), ces valeurs sont instables.

# **Étape 11.1 — Quels hyperparamètres comptent ?**
# *Ce que fait la cellule :* ANOVA fonctionnelle (fANOVA) sur chaque étude Optuna TPE, moyennée par version et modèle.
# *Pourquoi :* utile pour la discussion et pour réduire les espaces de recherche dans de futurs travaux. Instable avec peu d'essais.
# *Sortie :* `T9`.

# ============================================================================
# Cellule 66
# ============================================================================
# 11.1 fANOVA sur les études TPE
from optuna.importance import FanovaImportanceEvaluator, get_param_importances   # importance des hyperparamètres

storage = f"sqlite:///{(OUT / 'results' / 'optuna.db').resolve()}"   # base des essais Optuna
imp_rows = []                                                        # résultats
for s in optuna.study.get_all_study_summaries(storage=storage):      # pour chaque étude enregistrée
    parts = s.study_name.split("|")                                  # nom découpé en champs
    if len(parts) != 8: continue                                     # ancien format : ignoré
    v, F, H, model, seed, task, split, proto = parts                 # champs du nom
    if H != "H2_tpe" or task != TASK or split != SPLIT_MODE or proto != f"{PROTO.get(v, '3way-sc')}-{IMBALANCE}": continue   # études TPE de la configuration actuelle
    st = optuna.load_study(study_name=s.study_name, storage=storage)  # chargement de l'étude
    if len(st.trials) < 4: continue                                  # trop peu d'essais
    try:                                                             # la fANOVA peut échouer sur de petites études
        imp = get_param_importances(st, evaluator=FanovaImportanceEvaluator(seed=0))   # importance de chaque hyperparamètre
    except Exception as e:                                           # échec
        continue                                                     # étude ignorée
    for p, val in imp.items():                                       # pour chaque hyperparamètre
        imp_rows.append(dict(version=v, F=F, model=model, seed=seed, param=p, importance=val))   # importance
hp_imp = pd.DataFrame(imp_rows)                                      # tableau
if len(hp_imp):                                                      # résultats disponibles
    hp_tbl = hp_imp.groupby(["version", "model", "param"])["importance"].mean().unstack("version")   # moyenne par version et modèle
    hp_tbl.to_csv(OUT / "tables" / "T9_hyperparameter_importance.csv")   # pour l'article
    display(hp_tbl.round(3))                                         # affichage
else:                                                                # pas assez d'essais
    print("Not enough trials for fANOVA.")                      # signalement

# ## 12. QR3 — Stabilité des features sélectionnées
#
# - **Entre graines** (même version) : similarité de Jaccard et indice de Kuncheva (corrigé du hasard, pour k fixe).
# - **Entre versions** : on ramène les features retenues à leur nom commun quand elles en ont un, puis on mesure le recouvrement. Un faible recouvrement soutient H4 (pas de définitions communes).

# **Étape 12.1 — QR3 : stabilité des features sélectionnées.**
# *Ce que fait la cellule :* mesure le recouvrement (Jaccard, Kuncheva) des features retenues entre graines, puis entre chaque paire de versions via les noms alignés. Une ligne par version et régime : la sélection est calculée une fois par graine et ne dépend pas du modèle.
# *Pourquoi :* une sélection instable ou différente entre versions affaiblit toute recommandation « utilisez ces features ».
# *Sorties :* `T10`, `T11`.

# ============================================================================
# Cellule 69
# ============================================================================
# 12.1 Stabilité
from itertools import combinations                                   # toutes les paires

def jaccard(a, b):                                                   # recouvrement de deux ensembles (0 à 1)
    a, b = set(a), set(b)                                            # ensembles
    return len(a & b) / len(a | b) if a | b else np.nan              # intersection / union

def kuncheva(a, b, n):                                               # indice de Kuncheva (corrigé du hasard, k fixe)
    a, b = set(a), set(b); k = len(a)                                # ensembles et taille
    if k != len(b) or k in (0, n): return np.nan                     # non défini
    r = len(a & b)                                                   # éléments communs
    return (r * n - k * k) / (k * (n - k))                           # formule de Kuncheva

sel = runs[runs.F.isin(["F1_mi", "F2_embedded", "F3_rfe"]) & (runs.H == "H0_default")].copy()   # sélections à réglage par défaut
# La sélection F1-F3 est calculée une fois par (version, régime, graine) et partagée par tous les modèles (7.1) :
# on garde donc une ligne par (version, régime, graine), sinon chaque résultat serait répété une fois par modèle.
n_var = sel.groupby(["version", "F", "seed"])["selected"].nunique().max() if len(sel) else 1   # sélections distinctes entre modèles
if n_var > 1:                                                        # ne devrait pas arriver avec la sélection précalculée
    print("WARNING: the selection differs between models for the same (version, regime, seed): check selections.json.")
sel = sel.drop_duplicates(["version", "F", "seed"])                  # une sélection par (version, régime, graine)
sel["sel"] = sel["selected"].map(json.loads)                         # listes de features retenues
stab = []                                                            # stabilité entre graines
for (v, F), g in sel.groupby(["version", "F"]):                      # pour chaque version et régime
    sets = g.sort_values("seed")["sel"].tolist()                     # une sélection par graine
    n = DATA[v][0].shape[1]                                          # nombre total de features
    pairs = list(combinations(sets, 2))                              # toutes les paires de graines
    stab.append(dict(version=v, F=F, seeds_used=len(sets), n_pairs=len(pairs),   # identifiants et effectifs
                     jaccard_seeds=np.mean([jaccard(a, b) for a, b in pairs]) if pairs else np.nan,   # Jaccard moyen
                     kuncheva_seeds=np.mean([kuncheva(a, b, n) for a, b in pairs]) if pairs else np.nan))   # Kuncheva moyen
stab = pd.DataFrame(stab)                                            # tableau

to_common = {ALIGNED[n][v]: n for n in common for v in V}           # nom réel (dans chaque version) -> nom commun
cross = []                                                           # recouvrement entre versions, paire par paire
for F, g in sel.groupby("F"):                                        # pour chaque régime
    for va_, vb_ in PAIRS:                                           # pour chaque paire de versions
        ga, gb = g[g.version == va_], g[g.version == vb_]            # sélections des deux versions
        for s in sorted(set(ga.seed) & set(gb.seed)):                # graines communes
            a = ga[ga.seed == s]["sel"].iloc[0]; b = gb[gb.seed == s]["sel"].iloc[0]   # sélections de cette graine
            ca = {to_common[x] for x in a if x in to_common}; cb = {to_common[x] for x in b if x in to_common}   # ramenées aux noms communs
            cross.append(dict(pair=f"{va_}-{vb_}", F=F, seed=s, n_aligned_1=len(ca), n_aligned_2=len(cb),   # features communes retenues
                              jaccard_between_versions=jaccard(ca, cb)))   # recouvrement entre les deux versions
cross = (pd.DataFrame(cross).groupby(["pair", "F"]).mean(numeric_only=True).drop(columns="seed")   # moyenne sur les graines
         if cross else pd.DataFrame(columns=["jaccard_between_versions"]))   # vide si une seule version a tourné
stab.to_csv(OUT / "tables" / "T10_QR3_seed_stability.csv", index=False)   # pour l'article
cross.to_csv(OUT / "tables" / "T11_QR3_cross_version_overlap.csv")   # pour l'article
display(stab.round(3))                                               # affichage
print("The overlap between versions only covers the aligned features kept (n_aligned): version-specific features are not included.")
show(cross.round(3))                                                       # affichage


# ## 13. QR4 — Transfert croisé entre versions et ablation
#
# Sur les seules features alignées, on entraîne sur une version et on teste sur chacune des autres (matrice 3 × 3). La référence est la performance intra-version sur le même sous-ensemble (F4). Les échelles diffèrent entre versions (fenêtres vs flux, unités différentes). On lit donc le transfert de deux façons :
#
# - **échelle de la source** : la transformation par quantiles est ajustée sur la source et appliquée telle quelle à la cible. C'est le déploiement sans aucune adaptation ;
# - **échelle propre à chaque version** : la cible est transformée par ses propres quantiles, ajustés sur son train + validation **sans étiquettes**. C'est une adaptation minimale, réaliste dès qu'on dispose de trafic non étiqueté de la cible.
#
# Chaque score est comparé au plancher d'une prédiction constante. La cellule signale aussi les prédictions dégénérées (une seule famille prédite presque partout).
#
# Une chute qui disparaît avec l'échelle propre à chaque version vient des unités et des distributions des colonnes alignées ; une chute qui reste montre que les règles apprises ne se transposent pas : c'est seulement dans ce second cas que l'argument « même trafic, vérités différentes » tient.
#
# L'**ablation 13.2** vérifie ensuite si les scores de A1 reposent sur IAT, Number et Weight, des features soupçonnées de refléter le découpage des captures plutôt que le trafic. L'**analyse 13.3** mesure la part de trafic de fond dans les captures d'attaque de B, étiquetées par leur nom de fichier.

# **Étape 13.1 — QR4 : transfert entre versions.**
# *Ce que fait la cellule :* sur les notions alignées, entraîne un modèle par version source (train + validation) et le teste sur la partie test de chaque version, avec les deux mises à l'échelle décrites ci-dessus. La diagonale (source = cible) sert de référence ; le plancher constant et la part de la famille la plus prédite sont enregistrés.
# *Pourquoi :* c'est le test le plus direct de « même trafic, vérités différentes ».
# *Sortie :* `T12`.

# ============================================================================
# Cellule 72
# ============================================================================
# ---------------------------------------------------------------------------
# Cache par unité de calcul (reprise après interruption ou nouvelle exécution)
# ---------------------------------------------------------------------------
import zlib

def stable_hash(*parts):                                             # empreinte stable d'une suite de valeurs (indépendante de PYTHONHASHSEED)
    return zlib.crc32("|".join(map(str, parts)).encode())

def recompute(name):                                                 # --recompute all ou --recompute transfer,R1,...
    want = {m.strip() for m in (ARGS.recompute or "").split(",") if m.strip()}
    return "all" in want or name in want

UNIT_SCHEMA = 2                                                       # à incrémenter si les colonnes d'un cache changent

class UnitStore:
    """Persistent cache of finished units of work.
    Each unit (e.g. version x seed x model) is written to disk as soon as it finishes (appended CSV); a new
    execution skips the units already present. The file name holds a fingerprint of the data (SAMPLE_FP) and of the
    settings that change the result: changing one of them opens a new cache without overwriting the old one."""
    def __init__(self, name, settings=None):
        cfg = {"schema": UNIT_SCHEMA, "data": SAMPLE_FP, "task": TASK, "split": SPLIT_MODE, "imbalance": IMBALANCE, **(settings or {})}
        fp = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]
        folder = OUT / "cache" / "units"; folder.mkdir(parents=True, exist_ok=True)
        self.name, self.path = name, folder / f"{name}_{fp}.csv"
        if self.path.exists() and recompute(name):
            self.path.rename(self.path.with_suffix(f".old{int(time.time())}.csv"))
        self.df = pd.read_csv(self.path, low_memory=False) if self.path.exists() else pd.DataFrame(columns=["_unit"])
        self.done = set(self.df["_unit"].astype(str))
        self.new = 0
    def has(self, *unit):
        return "|".join(map(str, unit)) in self.done
    def add(self, unit, rows):
        """Stores the rows of a finished unit (list of dicts, possibly empty)."""
        u = "|".join(map(str, unit))
        rows = [dict(r, _unit=u) for r in rows] or [dict(_unit=u, _empty=1)]
        part = pd.DataFrame(rows)
        if self.path.exists():                                       # colonnes nouvelles : réécriture complète, sinon ajout
            head = pd.read_csv(self.path, nrows=0).columns
            if set(part.columns) - set(head):
                pd.concat([pd.read_csv(self.path, low_memory=False), part], ignore_index=True).to_csv(self.path, index=False)
            else:
                part.reindex(columns=head).to_csv(self.path, mode="a", header=False, index=False)
        else:
            part.to_csv(self.path, index=False)
        self.df = pd.concat([self.df, part], ignore_index=True); self.done.add(u); self.new += 1
    def frame(self):
        d = self.df
        if "_empty" in d.columns:
            d = d[d["_empty"].isna()]
        return d.drop(columns=[c for c in ("_unit", "_empty") if c in d.columns]).reset_index(drop=True)
    def report(self):
        print(f"  [cache {self.name}] {len(self.done) - self.new} unit(s) reused, {self.new} computed -> {self.path.name}")

# 13.1 Transfert
from sklearn.preprocessing import QuantileTransformer                # ramène chaque feature à une même échelle (rangs)

TR_LABELS = sorted(set.intersection(*[set(DATA[v][1]) for v in V]))  # familles présentes dans toutes les versions
TR_LE = LabelEncoder().fit(TR_LABELS)                                # codage commun à toutes les versions

def transfer_parts(v, seed):                                         # lignes d'ajustement (train + validation) et de test d'une version
    y = DATA[v][1]                                                   # familles
    m = y.isin(TR_LABELS).values                                     # lignes des familles communes
    y_enc = TR_LE.transform(y[m])                                    # cible codée
    tr, va, te = three_way_split(y_enc, DATA[v][2][m], seed)         # même découpage que la boucle
    fit = np.concatenate([tr, va])                                   # train + validation
    X = ALIGNED_DATA[v][m]                                           # features alignées
    return X.iloc[fit], y_enc[fit], X.iloc[te], y_enc[te]            # ajustement (X, y) et test (X, y)

def scaler(seed):                                                    # imputation + mise à l'échelle par quantiles
    return Pipeline([("impute", SimpleImputer(strategy="median")),   # NaN remplacés par la médiane
                     ("qt", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed))])   # rangs -> loi normale

def constant_floor(y_true, n_classes):                               # meilleure Macro-F1 atteignable en prédisant toujours la même famille
    n = np.bincount(y_true, minlength=n_classes)                     # effectifs du test
    return float((2 * n / (len(y_true) + n)).max() / n_classes)      # F1 de la famille prédite, divisée par le nombre de familles

tr_rows = []                                                         # résultats
K = len(TR_LABELS)                                                   # nombre de familles
TR_STORE = UnitStore("transfer", {"labels": TR_LABELS, "versions": V, "aligned": common})
for s in SEEDS:                                                      # pour chaque graine
    if all(TR_STORE.has(s, model, src) for model in MODELS for src in V): continue   # graine déjà calculée (cache)
    parts = {v: transfer_parts(v, s) for v in V}                     # découpages de toutes les versions
    own = {v: scaler(s).fit(parts[v][0]) for v in V}                 # échelle propre à chaque version, ajustée sur son train + validation, SANS étiquettes
    for model in MODELS:                                             # pour chaque modèle
        for src in V:                                                # un seul entraînement par version source
            if TR_STORE.has(s, model, src): continue                 # unité déjà en cache
            tr_rows = []                                             # lignes de cette unité
            Xf, yf, _, _ = parts[src]                                # données d'ajustement de la source
            pipe = Pipeline([("impute", SimpleImputer(strategy="median")),   # imputation (ajustée sur la source)
                             ("qt", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=s)),   # échelle ajustée sur la source
                             ("balance", make_sampler(model, s)),    # même gestion du déséquilibre
                             ("model", make_model(model, {}, s))])   # modèle (défauts)
            pipe.fit(Xf, yf)                                         # entraînement sur la source
            for dst in V:                                            # test sur chaque version (diagonale = référence intra-version)
                _, _, Xt, yt = parts[dst]                            # partie test de la cible
                preds = {"source": pipe.predict(Xt)}                 # échelle de la source appliquée telle quelle à la cible
                preds["domain"] = (preds["source"] if src == dst    # même échelle sur la diagonale
                                    else pipe.named_steps["model"].predict(own[dst].transform(Xt)))   # cible remise à l'échelle avec SA propre transformation
                for ech, pred in preds.items():                      # pour chaque mise à l'échelle
                    rec = recall_score(yt, pred, average=None, labels=np.arange(K), zero_division=0)   # rappel par famille
                    top = np.bincount(pred, minlength=K)             # familles prédites
                    tr_rows.append(dict(model=model, seed=s, train=src, test=dst, scaling=ech,   # identifiants
                                        macro_f1=f1_score(yt, pred, average="macro"),            # Macro-F1
                                        constant_floor_f1=constant_floor(yt, K),                 # meilleure prédiction constante sur cette cible
                                        dominant_predicted_family=TR_LABELS[int(top.argmax())],  # famille la plus prédite
                                        dominant_share=float(top.max() / len(pred)),             # sa part : proche de 1 = prédiction dégénérée
                                        **{f"recall_{k}": r for k, r in zip(TR_LABELS, np.round(rec, 3))}))   # rappels
            TR_STORE.add((s, model, src), tr_rows)                   # unité terminée -> disque
TR_STORE.report()
transf = TR_STORE.frame()                                            # tableau détaillé (cache + nouveaux calculs)
transf_tbl = (transf.groupby(["model", "train", "test", "scaling"])   # résumé par modèle, source, cible et mise à l'échelle
              .agg(mean=("macro_f1", "mean"), std=("macro_f1", "std"), constant_floor_f1=("constant_floor_f1", "mean"),
                   dominant_share=("dominant_share", "mean")).round(4))
transf.to_csv(OUT / "tables" / "T12_QR4_transfer_detail.csv", index=False)   # détail
transf_tbl.to_csv(OUT / "tables" / "T12_QR4_transfer.csv")          # résumé pour l'article
tm2 = transf.groupby(["scaling", "train", "test"])["macro_f1"].mean().unstack()   # moyennes tous modèles confondus
for ech, titre in (("source", "Scaling fitted on the source only"), ("domain", "Scaling fitted on each version (no labels)")):
    print(titre); display(tm2.loc[ech].reindex(index=V, columns=V).round(3))   # matrices source x cible
deg = transf[(transf.train != transf.test) & (transf.dominant_share > 0.9)]   # transferts où une seule famille est prédite presque partout
print(f"Degenerate predictions (one family predicted for more than 90% of rows): "
      f"{len(deg[deg.scaling == 'source'])} with source scaling, {len(deg[deg.scaling == 'domain'])} with per-version scaling, "
      f"out of {int((transf.train != transf.test).sum() / 2)} transfers.")
print("Reading: a drop that disappears with per-version scaling comes from units and distributions of the aligned columns; "
      "a drop that remains shows that learned rules do not transfer. Always compare with the constant floor.")
show(transf_tbl)                                                           # affichage


# **Étape 13.1b — Transfert sans la notion de temps entre paquets (ajout du 19 décembre 2026).**
# *Ce que fait la cellule :* refait le transfert de 13.1 en retirant des notions alignées celles qui reposent, dans une version au moins, sur une colonne soupçonnée (IAT). Même découpage, mêmes modèles, mêmes deux mises à l'échelle.
# *Pourquoi :* la section 4.4 montre qu'IAT ne mesure pas la même chose dans A1 et dans les autres versions. Le transfert de 13.1 s'appuie donc en partie sur une colonne sans équivalent réel. Cette cellule mesure ce que vaut le transfert sans elle.
# *Sorties :* `T12b_QR4_transfer_without_IAT.csv` (et `_detail`), `T12c_QR4_transfer_with_vs_without_IAT.csv`, figure 4b.

# ============================================================================
# Cellule 72b (ajout du 19 décembre 2026)
# ============================================================================
# 13.1b Transfert sans les notions alignées construites sur une colonne soupçonnée
_low_sus = {s.lower() for s in SUSPECT_FEATURES}                     # colonnes soupçonnées, sans tenir compte de la casse
SUS_NOTIONS = [n for n in common if any(str(ALIGNED[n][v]).lower() in _low_sus for v in V)]   # notions fondées sur une colonne soupçonnée dans une version au moins
COMMON_NS = [n for n in common if n not in SUS_NOTIONS]              # notions alignées restantes
transf_ns = pd.DataFrame()                                           # résultat (vide si l'analyse est sans objet)
if not SUS_NOTIONS or len(COMMON_NS) < 2:                            # rien à retirer, ou plus assez de notions
    print("13.1b skipped: no aligned notion relies on a suspected column.")
else:
    print(f"13.1b Transfer without {SUS_NOTIONS}: {len(COMMON_NS)} aligned notions instead of {len(common)}")
    TRN_STORE = UnitStore("transfer_no_suspects", {"labels": TR_LABELS, "versions": V, "aligned": COMMON_NS})
    for s in SEEDS:                                                  # pour chaque graine
        if all(TRN_STORE.has(s, model, src) for model in MODELS for src in V): continue   # graine déjà calculée (cache)
        parts_ns = {}                                                # découpages de toutes les versions, sans les notions retirées
        for v in V:
            Xf_, yf_, Xt_, yt_ = transfer_parts(v, s)                # même découpage qu'en 13.1
            parts_ns[v] = (Xf_[COMMON_NS], yf_, Xt_[COMMON_NS], yt_)
        own_ns = {v: scaler(s).fit(parts_ns[v][0]) for v in V}       # échelle propre à chaque version, ajustée sans étiquettes
        for model in MODELS:                                         # pour chaque modèle
            for src in V:                                            # un seul entraînement par version source
                if TRN_STORE.has(s, model, src): continue            # unité déjà en cache
                rows_ns = []                                         # lignes de cette unité
                Xf_, yf_, _, _ = parts_ns[src]                       # données d'ajustement de la source
                pipe_ns = Pipeline([("impute", SimpleImputer(strategy="median")),   # même chaîne qu'en 13.1
                                    ("qt", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=s)),
                                    ("balance", make_sampler(model, s)),
                                    ("model", make_model(model, {}, s))])
                pipe_ns.fit(Xf_, yf_)                                # entraînement sur la source
                for dst in V:                                        # test sur chaque version
                    _, _, Xt_, yt_ = parts_ns[dst]                   # partie test de la cible
                    preds_ns = {"source": pipe_ns.predict(Xt_)}      # échelle de la source appliquée telle quelle
                    preds_ns["domain"] = (preds_ns["source"] if src == dst
                                          else pipe_ns.named_steps["model"].predict(own_ns[dst].transform(Xt_)))   # cible remise à sa propre échelle
                    for ech, pred in preds_ns.items():               # pour chaque mise à l'échelle
                        top = np.bincount(pred, minlength=K)         # familles prédites
                        rows_ns.append(dict(model=model, seed=s, train=src, test=dst, scaling=ech,
                                            macro_f1=f1_score(yt_, pred, average="macro"),
                                            constant_floor_f1=constant_floor(yt_, K),
                                            dominant_predicted_family=TR_LABELS[int(top.argmax())],
                                            dominant_share=float(top.max() / len(pred))))
                TRN_STORE.add((s, model, src), rows_ns)              # unité terminée -> disque
    TRN_STORE.report()
    transf_ns = TRN_STORE.frame()                                    # tableau détaillé (cache + nouveaux calculs)
    transf_ns.to_csv(OUT / "tables" / "T12b_QR4_transfer_without_IAT_detail.csv", index=False)   # détail
    (transf_ns.groupby(["model", "train", "test", "scaling"])        # résumé par modèle, source, cible et mise à l'échelle
     .agg(mean=("macro_f1", "mean"), std=("macro_f1", "std"), constant_floor_f1=("constant_floor_f1", "mean"),
          dominant_share=("dominant_share", "mean")).round(4)).to_csv(OUT / "tables" / "T12b_QR4_transfer_without_IAT.csv")
    _with, _without = "all_aligned_notions", "without_" + "_".join(SUS_NOTIONS)   # noms des deux variantes (colonnes du tableau)
    cmp_ns = (pd.concat([transf.assign(notions=_with), transf_ns.assign(notions=_without)], ignore_index=True)
              .groupby(["scaling", "train", "test", "notions"])["macro_f1"].mean().unstack("notions")[[_with, _without]])   # moyenne sur modèles et graines
    cmp_ns["gap_pts"] = 100 * (cmp_ns[_without] - cmp_ns[_with])     # écart en points
    cmp_ns["constant_floor_f1"] = transf.groupby(["scaling", "train", "test"])["constant_floor_f1"].mean()   # plancher d'une prédiction constante
    cmp_ns.round(4).to_csv(OUT / "tables" / "T12c_QR4_transfer_with_vs_without_IAT.csv")   # pour l'article
    tm_ns = transf_ns.groupby(["scaling", "train", "test"])["macro_f1"].mean().unstack()   # moyennes tous modèles confondus
    for ech, titre in (("source", "Without IAT, scaling fitted on the source only"), ("domain", "Without IAT, scaling fitted on each version (no labels)")):
        print(titre); display(tm_ns.loc[ech].reindex(index=V, columns=V).round(3))   # matrices source x cible
    off_ns = cmp_ns[cmp_ns.index.get_level_values("train") != cmp_ns.index.get_level_values("test")]   # transferts entre versions différentes
    print(f"Transfers between different versions: mean Macro-F1 {off_ns[_with].mean():.3f} with the {len(common)} aligned notions, {off_ns[_without].mean():.3f} without "
          f"{'/'.join(SUS_NOTIONS)}; largest change {off_ns['gap_pts'].abs().max():.1f} points; highest value without it {off_ns[_without].max():.3f}.")
    if HAS_MPL:                                                      # figure 4b : mêmes matrices que la figure 4, sans la notion retirée
        n_ns = len(V)
        fig, axes = plt.subplots(1, 2, figsize=((1.3 * n_ns + 1.4) * 2, 1.1 * n_ns + 1.2))
        for ax, (ech, titre) in zip(np.atleast_1d(axes), (("source", "Source scaling"), ("domain", "Per-version scaling"))):
            tm_ = tm_ns.loc[ech].reindex(index=V, columns=V)
            ax.imshow(tm_.values, cmap="magma", vmin=0, vmax=1)
            ax.set_xticks(range(n_ns), [f"test {c}" for c in tm_.columns]); ax.set_yticks(range(n_ns), [f"train {i}" for i in tm_.index])
            for i in range(n_ns):
                for j in range(n_ns):
                    ax.text(j, i, f"{tm_.values[i, j]:.2f}", ha="center", va="center", color="white" if tm_.values[i, j] < 0.6 else "black")
            ax.set_title(titre, fontsize=9)
        fig.suptitle(f"Transfer between versions without {'/'.join(SUS_NOTIONS)} ({len(COMMON_NS)} aligned notions): mean Macro-F1", fontsize=10)
        fig.tight_layout()
        save(fig, "fig4b_transfer_without_IAT")

# **Étape 13.2 — Ablation des features soupçonnées de fuite.**
# *Ce que fait la cellule :* dans chaque version qui les contient, compare toutes les features, toutes sauf IAT/Number/Weight, chacune retirée seule, et ces features seules ; mêmes découpages et graines que la boucle, défauts des modèles. Le tableau donne la moyenne, la médiane et l'étendue des écarts : LightGBM aux paramètres par défaut peut s'effondrer sur une graine, ce qui fausse la moyenne.
# *Pourquoi :* les scores quasi parfaits publiés sur CICIoT2023 (46 features) pourraient venir de features qui reflètent le découpage des captures plutôt que le trafic. Si les retirer coûte peu, le résultat tient ; si elles suffisent seules, c'est un raccourci.
# *Sorties :* `T13_ablation_fuite.csv`, figure 6.

# ============================================================================
# Cellule 74
# ============================================================================
# 13.2 Ablation des features soupçonnées de fuite (IAT, Number, Weight)
# Dans CICIoT2023, IAT, Number et Weight dépendent de la façon dont les captures ont été découpées et agrégées, pas du
# comportement du trafic. Si elles portent seules l'essentiel du score, le modèle reconnaît la capture, pas l'attaque.
# Protocole : mêmes découpages 3 voies et mêmes graines que la boucle, F0 + H0 (défauts), lignes de validation ajoutées au train.
ABL_MODELS = [m for m in ("lgbm", "rf") if m in MODELS] or MODELS[:1]   # modèles d'arbres (les plus sensibles aux features « raccourci »)
abl_rows = []                                                        # résultats
ABL_STORE = UnitStore("ablation", {"models": ABL_MODELS, "suspects": SUSPECT_FEATURES})
for v in V:                                                          # pour chaque version
    X, y, meta = DATA[v]                                             # données
    low = {c.lower(): c for c in X.columns}                          # recherche insensible à la casse
    sus = [low[s.lower()] for s in SUSPECT_FEATURES if s.lower() in low]   # features soupçonnées présentes dans cette version
    if not sus:                                                      # aucune (ex. CICFlowMeter)
        print(f"{v}: no suspected feature present, ablation not applicable"); continue   # rien à faire
    sets = {"all_features": list(X.columns), "without suspects": [c for c in X.columns if c not in sus],   # jeux de features comparés
            "suspects only": sus, **{f"without {s}": [c for c in X.columns if c != s] for s in sus}}
    le = LabelEncoder().fit(y); y_enc = le.transform(y)              # cible codée
    for s in SEEDS:                                                  # pour chaque graine
        if all(ABL_STORE.has(v, s, m_) for m_ in ABL_MODELS): continue   # graine déjà en cache
        tr, va, te = three_way_split(y_enc, meta, s)                 # même découpage que la boucle
        fit_idx = np.concatenate([tr, va])                           # train + validation
        for model in ABL_MODELS:                                     # pour chaque modèle
            if ABL_STORE.has(v, s, model): continue                  # unité déjà en cache
            abl_rows = []                                            # lignes de cette unité
            for name, cols in sets.items():                          # pour chaque jeu
                pipe = make_pipeline(model, "F0_all", {}, s, len(cols)).fit(X.iloc[fit_idx][cols], y_enc[fit_idx])   # ajustement
                pred = pipe.predict(X.iloc[te][cols])                # test
                abl_rows.append(dict(version=v, model=model, seed=s, feature_set=name, n_features=len(cols),   # identifiants
                                     macro_f1=f1_score(y_enc[te], pred, average="macro")))   # Macro-F1
            ABL_STORE.add((v, s, model), abl_rows)                   # unité terminée -> disque
ABL_STORE.report()
abl = ABL_STORE.frame()                                              # tableau détaillé (cache + nouveaux calculs)
if len(abl):                                                         # ablation réalisée
    ref = abl[abl.feature_set == "all_features"].set_index(["version", "model", "seed"])["macro_f1"]   # score avec toutes les features
    abl["delta_pts"] = 100 * (abl["macro_f1"] - abl.set_index(["version", "model", "seed"]).index.map(ref).to_numpy())   # écart apparié en points
    abl_tbl = abl.groupby(["version", "model", "feature_set"]).agg(n_features=("n_features", "first"), macro_f1=("macro_f1", "mean"),   # moyennes
                                                          delta_pts=("delta_pts", "mean"), delta_std=("delta_pts", "std"),
                                                          delta_median=("delta_pts", "median"), delta_min=("delta_pts", "min"),   # médiane et étendue :
                                                          delta_max=("delta_pts", "max"))                                         # robustes à une graine instable
    abl.to_csv(OUT / "tables" / "T13_leakage_ablation_detail.csv", index=False)   # détail
    abl_tbl.to_csv(OUT / "tables" / "T13_leakage_ablation.csv")        # résumé pour l'article
    display(abl_tbl.round(3))                                        # affichage
    print("Reading: a large drop 'without suspects' or a high score 'suspects only' indicates a shortcut "   # interprétation
          "tied to how captures were cut; a drop < 1 point indicates these features are replaceable.")
    inst = abl_tbl[(abl_tbl["delta_pts"] - abl_tbl["delta_median"]).abs() > 2]   # jeux où moyenne et médiane divergent de plus de 2 points
    if len(inst):                                                    # une graine au moins s'écarte fortement
        print(f"Warning: the mean differs from the median by more than 2 points for {[' / '.join(i) for i in inst.index]} "
              "(one unstable seed): report the median and the range.")
    if HAS_MPL:                                                      # figure 6
        t = abl_tbl.reset_index()                                    # tableau à plat
        t = t[t.feature_set != "all_features"]                                     # écarts seulement
        fig, ax = plt.subplots(figsize=(7, 0.35 * len(t) + 1.2))     # une figure
        lab = t.version + " · " + t.model + " · " + t.feature_set            # étiquettes
        ax.barh(lab, t.delta_median, xerr=[t.delta_median - t.delta_min, t.delta_max - t.delta_median],   # écart médian, étendue min-max sur les graines
                color=["#c0504d" if d < -1 else "#9aa5b1" for d in t.delta_median])   # rouge = plus d'un point perdu
        ax.axvline(0, color="black", lw=0.8); ax.invert_yaxis()      # zéro, ordre de lecture
        ax.set_xlabel("Macro-F1 gap vs all features (points; median and range over seeds)"); ax.set_title("Ablation of suspected features")   # axe et titre
        save(fig, "fig6_leakage_ablation")                             # enregistrement
else:                                                                # aucune version concernée
    abl_tbl = pd.DataFrame()                                         # tableau vide (utilisé en 15.1)

# **Étape 13.3 — Étiquettes par capture : part du trafic de fond.**
# *Ce que fait la cellule :* dans les versions qui gardent les adresses IP (B), repère les flux dont une extrémité est hors du réseau local du banc d'essai ; donne leur part par famille ; mesure le rappel de chaque famille séparément sur les flux locaux et sur ces flux externes ; refait l'évaluation sans ces flux dans les captures d'attaque, puis en les ré-étiquetant Benign.
# *Pourquoi :* l'étiquette d'un flux est celle de sa capture. Si une grande part des flux « d'attaque » est en réalité le trafic normal des objets connectés enregistré pendant l'attaque, l'écart de performance entre A2 et B mesure l'étiquetage autant que l'extracteur.
# *Vérifié le 27 novembre 2026 sur les fichiers complets de B* (`verification_donnees/`) : 58 % des flux de la capture bénigne ont une extrémité externe ; c'est aussi le cas de 45 à 64 % des flux de 10 des 15 attaques présentes (DDoS-ICMP_Flood, DDoS-ICMP_Fragmentation, Mirai-greeth_flood, VulnerabilityScan, DNS_Spoofing, MITM-ArpSpoofing, DictionaryBruteForce, SqlInjection, Uploading_Attack, XSS), contre 0,3 à 2,6 % pour les inondations SYN, UDP, HTTP et la fragmentation ACK.
# *Hypothèse à confirmer dans la documentation du jeu :* attaquants et victimes sont sur le réseau local `192.168.137.0/24`. Pour MITM et DNS spoofing, le trafic vers Internet est justement celui que l'attaque détourne : la lecture y est moins tranchée.
# *Sorties :* `T14a`, `T14b`, `T14c`.

# ============================================================================
# Cellule 76
# ============================================================================
# 13.3 Étiquettes par capture : trafic de fond dans les captures d'attaque (versions qui gardent les adresses IP)
# Dans ces jeux, l'étiquette d'une ligne est celle de sa capture. Or une capture d'attaque contient aussi le trafic normal
# des objets connectés. Hypothèse de travail : attaquants et victimes sont sur le réseau local du banc d'essai ; un flux dont
# une extrémité est sur Internet est donc du trafic de fond. C'est une borne basse (le trafic de fond local n'est pas compté),
# et une hypothèse à nuancer pour les attaques de type MITM ou DNS spoofing, qui détournent justement le trafic vers Internet.
LOCAL_PREFIX = "192.168.137."                                        # réseau local du banc d'essai CIC (à adapter pour un autre jeu)

def external_mask(v):                                                # True si le flux a une extrémité hors du réseau local, aligné sur DATA[v]
    df = DF_RAW[v]                                                   # échantillon brut (garde les identifiants)
    low = {_key(c): c for c in df.columns}                           # recherche insensible à la casse
    if "srcip" not in low or "dstip" not in low:                     # version sans adresses IP (A1, A2)
        return None                                                  # analyse sans objet
    s, t = df[low["srcip"]].astype(str), df[low["dstip"]].astype(str)   # adresses source et destination
    diffusion = t.str.startswith(("224.", "239.", "255.", "ff")) | t.str.endswith(".255") | s.eq("0.0.0.0")   # multidiffusion, diffusion, DHCP
    ext = ~(s.str.startswith(LOCAL_PREFIX) & t.str.startswith(LOCAL_PREFIX)) & ~diffusion   # au moins une extrémité externe
    return ext.to_numpy()[DATA[v][2]["row"].to_numpy()]              # mêmes lignes que les données nettoyées

noise_rows, diag_rows, sens_rows = [], [], []                        # parts de flux externes, diagnostic, sensibilité
LBL_STORE = UnitStore("capture_labels", {"models": ABL_MODELS, "local_prefix": LOCAL_PREFIX})
for v in V:                                                          # pour chaque version
    ext = external_mask(v)                                           # flux à extrémité externe
    if ext is None:                                                  # pas d'adresses IP
        print(f"{v}: no IP addresses in the files, analysis not applicable"); continue   # rien à faire
    X, y, meta = DATA[v]                                             # données
    fam = meta["family"].to_numpy()                                  # familles
    for f in FAMILIES:                                               # part de flux externes par famille
        mk = fam == f                                                # lignes de la famille
        if mk.sum(): noise_rows.append(dict(version=v, family=f, flows=int(mk.sum()), external_flows_pct=100 * ext[mk].mean()))   # part
    le = LabelEncoder().fit(y); y_enc = le.transform(y)              # cible codée
    if "Benign" not in le.classes_: continue                         # pas de classe bénigne : la suite n'a pas de sens
    benign = int(le.transform(["Benign"])[0])                        # code de la classe bénigne
    noisy = ext & (fam != "Benign")                                  # flux externes étiquetés « attaque » par leur capture
    y_alt = np.where(noisy, benign, y_enc)                           # variante : ces flux ré-étiquetés Benign
    for s in SEEDS:                                                  # pour chaque graine
        if all(LBL_STORE.has(v, s, m_) for m_ in ABL_MODELS): continue   # graine déjà en cache
        tr, va, te = three_way_split(y_enc, meta, s)                 # même découpage que la boucle
        fit_idx = np.concatenate([tr, va])                           # train + validation
        for model in ABL_MODELS:                                     # modèles d'arbres, défauts (F0 + H0)
            if LBL_STORE.has(v, s, model): continue                  # unité déjà en cache
            diag_rows, sens_rows = [], []                            # lignes de cette unité
            pipe = make_pipeline(model, "F0_all", {}, s, X.shape[1]).fit(X.iloc[fit_idx], y_enc[fit_idx])   # (a) référence : étiquettes des captures
            pred = pipe.predict(X.iloc[te])                          # prédictions sur le test
            for k, f in enumerate(le.classes_):                      # rappel par famille, flux locaux et externes séparés
                for part, mk in (("local", ~ext[te]), ("external", ext[te])):   # deux groupes de flux
                    sel_ = (y_enc[te] == k) & mk                     # lignes du test concernées
                    if sel_.sum():                                   # groupe non vide
                        diag_rows.append(dict(version=v, model=model, seed=s, family=f, flows=part, n=int(sel_.sum()),   # identifiants
                                              recall=float((pred[sel_] == k).mean()),                 # bien classés
                                              predicted_benign=float((pred[sel_] == benign).mean())))    # classés Benign
            fb, tb = fit_idx[~noisy[fit_idx]], te[~noisy[te]]        # (b) flux externes retirés des captures d'attaque, train et test
            f1_b = f1_c = np.nan                                     # variantes non calculables s'il ne reste qu'une famille
            if len(np.unique(y_enc[fb])) > 1 and len(tb):            # il reste au moins deux familles sans les flux externes
                pb = make_pipeline(model, "F0_all", {}, s, X.shape[1]).fit(X.iloc[fb], y_enc[fb]).predict(X.iloc[tb])   # ajustement et test
                f1_b = f1_score(y_enc[tb], pb, average="macro")      # Macro-F1 sans les flux externes
            if len(np.unique(y_alt[fit_idx])) > 1:                   # (c) flux externes des captures d'attaque ré-étiquetés Benign
                pc = make_pipeline(model, "F0_all", {}, s, X.shape[1]).fit(X.iloc[fit_idx], y_alt[fit_idx]).predict(X.iloc[te])   # ajustement et test
                f1_c = f1_score(y_alt[te], pc, average="macro")      # Macro-F1 avec les étiquettes corrigées
            sens_rows.append(dict(version=v, model=model, seed=s,    # Macro-F1 des trois lectures
                                  capture_labels=f1_score(y_enc[te], pred, average="macro"),
                                  without_external_flows=f1_b, external_as_benign=f1_c))
            LBL_STORE.add((v, s, model), [dict(r, kind="diag") for r in diag_rows] + [dict(r, kind="sens") for r in sens_rows])
LBL_STORE.report()
_lbl = LBL_STORE.frame()
_dcols = ["version", "model", "seed", "family", "flows", "n", "recall", "predicted_benign"]
_scols = ["version", "model", "seed", "capture_labels", "without_external_flows", "external_as_benign"]
diag_rows = _lbl.loc[_lbl["kind"] == "diag", _dcols].to_dict("records") if "kind" in _lbl.columns else []
sens_rows = _lbl.loc[_lbl["kind"] == "sens", _scols].to_dict("records") if "kind" in _lbl.columns else []

noise_tbl = pd.DataFrame(noise_rows)                                 # parts de flux externes
if len(noise_tbl):                                                   # au moins une version avec adresses IP
    noise_tbl.to_csv(OUT / "tables" / "T14a_external_flows_by_family.csv", index=False)   # pour l'article
    diag_tbl = (pd.DataFrame(diag_rows).groupby(["version", "model", "family", "flows"])   # moyenne sur les graines
                .agg(n=("n", "mean"), recall=("recall", "mean"), predicted_benign=("predicted_benign", "mean")).unstack("flows"))
    sens_tbl = pd.DataFrame(sens_rows).groupby(["version", "model"])[["capture_labels", "without_external_flows", "external_as_benign"]].agg(["mean", "std"])
    diag_tbl.to_csv(OUT / "tables" / "T14b_recall_local_vs_external_flows.csv")   # pour l'article
    sens_tbl.to_csv(OUT / "tables" / "T14c_label_sensitivity.csv")           # pour l'article
    display(noise_tbl.round(1)); display(diag_tbl.round(3)); display(sens_tbl.round(4))   # affichage
    print("Reading: if the recall of attack families is clearly lower on external flows than on local flows, "
          "these flows do not look like the attack of their capture: the performance gap of this version then partly comes "
          "from capture-level labelling, not from the extractor. "
          "Both variants also change the test set: they are sensitivity analyses, not new main results.")
else:                                                                # aucune version avec adresses IP
    diag_tbl, sens_tbl = pd.DataFrame(), pd.DataFrame()              # tableaux vides (utilisés en 15.1)

# ## 14. Figures pour l'article
#
# - **Figure 1** : parts de la variance de la Macro-F1, toutes versions puis dans chaque version (η² classique de 10.2b ; réponse visuelle à QR2).
# - **Figure 2** : carte F × H de la Macro-F1 moyenne, un panneau par version (même échelle).
# - **Figure 3** : coût du meilleur régime de sélection contre gain du réglage, par modèle.
# - **Figure 4** : matrices de transfert entraînement → test (n × n), avec l'échelle de la source et avec l'échelle propre à chaque version.
# - **Figure 6** (produite en 13.2) : ablation des features soupçonnées de fuite.
# - **Figure 5** (produite en 9.2) : matrices de confusion de la meilleure configuration, par version.
#
# Toutes les figures sont enregistrées en PNG (300 dpi) et PDF dans `outputs/figures`.

# **Étape 14.1 — Figures de l'article.**
# *Ce que fait la cellule :* produit les figures 1 à 4 en PNG 300 dpi et en PDF, avec une série, un panneau ou une ligne par version.

# ============================================================================
# Cellule 79
# ============================================================================
# 14.1 Figures
if HAS_MPL:                                                          # figures seulement si matplotlib fonctionne
    import matplotlib.pyplot as plt                                  # tracé
    plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})   # style sobre

def save(fig, name):                                                 # enregistre en PNG et PDF
    for ext in ("png", "pdf"):                                       # deux formats
        fig.savefig(OUT / "figures" / f"{name}.{ext}", bbox_inches="tight", dpi=300)   # 300 dpi
    plt.close("all")                                                       # affichage

RV = [v for v in V if v in set(runs.version)]                        # versions effectivement exécutées

# Figure 1 : parts de la variance de la Macro-F1 (eta² classique, 10.2b)
def nom_terme(t):                                                    # "C(V):C(F)" -> "version × features"
    court = {"C(V)": "version", "C(M)": "model", "C(F)": "features", "C(H)": "tuning", "Residual": "residual"}   # noms lisibles
    return " × ".join(court.get(p, p) for p in t.split(":"))         # termes d'interaction joints par ×

if HAS_MPL and len(eta_cls):                                         # si les parts de variance existent
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})   # deux panneaux
    g = 100 * aov_full["eta2"].sort_values()                         # parts de la variance totale, toutes versions
    axes[0].barh([nom_terme(t) for t in g.index], g.values, color="#4c72b0")   # une barre par terme
    for i, x in enumerate(g.values):                                 # valeur au bout de chaque barre
        axes[0].text(x, i, f"  {x:.1f} %" if x >= 1 else f"  {x:.2f} %", va="center", fontsize=8)   # part en %
    axes[0].set_xlim(0, max(g.values) * 1.18); axes[0].set_xlabel("Share of total Macro-F1 variance (%)")   # axe
    axes[0].set_title("All versions: what makes Macro-F1 vary", fontsize=10)   # titre
    e = 100 * eta_cls.groupby(level="version").mean()                # dans chaque version : moyenne sur les modèles
    xs = np.arange(len(e.columns)); w = 0.8 / len(e.index)           # positions et largeur des barres
    for i, v in enumerate(e.index):                                  # une série par version
        axes[1].bar(xs + (i - (len(e.index) - 1) / 2) * w, e.loc[v], width=w, label=v)   # barres
    axes[1].set_xticks(xs, [nom_terme(c) for c in e.columns])        # features, réglage, features × réglage, résidu
    axes[1].set_ylabel("Share of variance (%)"); axes[1].legend(frameon=False)   # axe et légende
    axes[1].set_title("Within each version (mean over models)", fontsize=10)   # titre
    fig.tight_layout()                                               # mise en page
    save(fig, "fig1_eta2_by_version")                               # enregistrement

# Figure 2 : Macro-F1 moyenne par régime F x H, un panneau par version
if HAS_MPL and RV:                                                   # figure
    fig, axes = plt.subplots(1, len(RV), figsize=(4.6 * len(RV), 3.4), sharey=True)   # panneaux
    for ax, v in zip(np.atleast_1d(axes), RV):                       # pour chaque version
        m = runs[runs.version == v].pivot_table(index="F", columns="H", values="macro_f1", aggfunc="mean").reindex(F_REGIMES)   # tableau F x H
        im = ax.imshow(m.values, cmap="viridis", aspect="auto", vmin=runs.macro_f1.min(), vmax=runs.macro_f1.max())   # même échelle partout
        ax.set_xticks(range(len(m.columns)), m.columns, rotation=20); ax.set_yticks(range(len(m.index)), m.index)   # étiquettes
        for i in range(m.shape[0]):                                  # annotation de chaque case
            for j in range(m.shape[1]):                              # valeur
                ax.text(j, i, f"{m.values[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)   # Macro-F1
        ax.set_title(f"{v}: mean Macro-F1", fontsize=9)          # titre
    fig.colorbar(im, ax=axes, shrink=0.8)                            # échelle
    save(fig, "fig2_heatmap_FxH")                                    # enregistrement

# Figure 3 : coût de la sélection de features contre gain du réglage, par modèle
es = effects_summary.reset_index().groupby(["version", "model"]).agg(feature_effect=("feature_effect", "max"),   # régime de sélection le moins coûteux
                                                                     tunability=("tunability", "mean"))        # gain du réglage (toutes features)
es["selection_cost"] = -es["feature_effect"]                         # points perdus en réduisant les features (négatif = la sélection fait gagner)
if HAS_MPL:                                                          # figure
    fig, ax = plt.subplots(figsize=(5, 4))                           # une figure
    for v, mk in zip(RV, "os^Dv"):                                   # un symbole par version
        if v not in es.index.get_level_values(0): continue           # version absente
        sub = es.loc[v]                                              # ses modèles
        ax.scatter(100 * sub["tunability"], 100 * sub["selection_cost"], marker=mk, label=v)   # un point par modèle
        for mname, r in sub.iterrows():                              # étiquettes
            ax.annotate(mname, (100 * r["tunability"], 100 * r["selection_cost"]), fontsize=8, xytext=(4, 2), textcoords="offset points")   # nom du modèle
    lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]   # bornes communes
    ax.plot(lim, lim, ls="--", lw=0.8, color="grey"); ax.set_xlim(lim); ax.set_ylim(lim)   # diagonale
    ax.axhline(0, color="black", lw=0.5); ax.axvline(0, color="black", lw=0.5)   # zéro : sous l'horizontale, la sélection fait gagner
    ax.set_xlabel("Gain from H2 tuning, all features (Macro-F1 points)")   # axe horizontal
    ax.set_ylabel("Cost of the best selection regime (points lost)")   # axe vertical
    ax.set_title("Above the diagonal: reducing features\ncosts more than tuning brings", fontsize=10); ax.legend(frameon=False)   # titre et légende
    save(fig, "fig3_features_vs_tunability")                         # enregistrement

# Figure 4 : matrices de transfert n x n, selon la mise à l'échelle de la cible
if HAS_MPL:                                                          # figure
    n = len(V)                                                       # nombre de versions
    echs = [e_ for e_ in ("source", "domain") if e_ in set(transf.scaling)]   # mises à l'échelle calculées en 13.1
    titres = {"source": "Source scaling", "domain": "Per-version scaling"}   # titres des panneaux
    fig, axes = plt.subplots(1, len(echs), figsize=((1.3 * n + 1.4) * len(echs), 1.1 * n + 1.2))   # un panneau par mise à l'échelle
    for ax, ech in zip(np.atleast_1d(axes), echs):                   # pour chaque mise à l'échelle
        tm = transf[transf.scaling == ech].groupby(["train", "test"])["macro_f1"].mean().unstack().reindex(index=V, columns=V)   # Macro-F1 moyenne
        im = ax.imshow(tm.values, cmap="magma", vmin=0, vmax=1)      # carte de chaleur
        ax.set_xticks(range(n), [f"test {c}" for c in tm.columns]); ax.set_yticks(range(n), [f"train {i}" for i in tm.index])   # étiquettes
        for i in range(n):                                           # annotation
            for j in range(n):                                       # de chaque case
                ax.text(j, i, f"{tm.values[i, j]:.2f}", ha="center", va="center", color="white" if tm.values[i, j] < 0.6 else "black")   # valeur
        ax.set_title(titres[ech], fontsize=9)                        # titre du panneau
    fig.suptitle("Transfer between versions (aligned features): mean Macro-F1", fontsize=10)   # titre général
    fig.tight_layout()                                               # mise en page
    save(fig, "fig4_transfer")                                      # enregistrement


# ## 15. Conclusion
#
# La cellule suivante rédige un premier jet de conclusion à partir des résultats (valeurs moyennes, sans interprétation causale). Relisez-le : il sert de point de départ, pas de texte final.

# **Étape 15.1 — Brouillon de conclusion.**
# *Ce que fait la cellule :* remplit un texte de conclusion avec les chiffres clés et liste les menaces à la validité. À relire et réécrire.

# ============================================================================
# Cellule 82
# ============================================================================
# 15.1 Synthèse chiffrée et brouillon de conclusion
def pts(x): return f"{100 * x:+.2f} pts"                             # écart en points de Macro-F1

lines = []                                                           # lignes de la synthèse
lines.append("- Files read: " + ", ".join(f"{v} {len(USED[v])}" for v in V) + ".")   # ce que chaque version contient réellement
if INCOMPLETE:                                                       # téléchargements non terminés repérés en 1.4
    lines.append("- Incomplete downloads, not read: " + "; ".join(
        f"{v}: {len(i['vides'])} zero-byte file(s), {len(i['restes'])} download leftover(s)" for v, i in INCOMPLETE.items())
        + " (T0c_telechargements_incomplets.csv).")
for v in V:                                                          # pour chaque version
    if v not in effects_summary.index.get_level_values(0): continue  # version absente
    sub = effects_summary.loc[v]                                     # effets de la version
    fe = sub["feature_effect"].groupby(level="model").max()          # régime de sélection le moins coûteux, par modèle
    tu = sub["tunability"].groupby(level="model").mean()             # tunability par modèle
    plus_cher = [m for m in fe.index if -fe[m] > tu[m]]              # modèles où la sélection coûte plus que le réglage ne rapporte
    gagne = [m for m in fe.index if fe[m] > 0]                       # modèles où un régime de sélection dépasse toutes les features
    lines.append(f"- {v} ({VERSIONS[v]['title']}): moving from all features to the best selection regime changes Macro-F1 by "   # phrase de synthèse
                 f"{pts(fe.mean())} on average, H2 tuning by {pts(tu.mean())}; selection costs more than tuning brings for "
                 f"{len(plus_cher)}/{len(fe)} models ({', '.join(plus_cher) or 'none'})"
                 + (f"; a selection regime beats F0 for {', '.join(gagne)}." if gagne else "; no selection regime beats F0."))
if "C(F)" in aov_full.index:                                         # parts de variance disponibles (10.2b)
    g = 100 * aov_full["eta2"]                                       # parts de la variance totale, en %
    lines.append(f"- Shares of total Macro-F1 variance: version {g.get('C(V)', np.nan):.1f} %, model {g.get('C(M)', np.nan):.1f} %, "   # phrase
                 f"version × model {g.get('C(V):C(M)', np.nan):.1f} %, features {g.get('C(F)', np.nan):.2f} %, tuning {g.get('C(H)', np.nan):.2f} %, "
                 f"version × features {g.get('C(V):C(F)', np.nan):.2f} %; features / tuning ratio = {ratio_FH:.1f}.")
    gp, g2 = aov_global["eta2_partial"], aov_noF4["eta2_partial"]    # eta² partiels du modèle de 10.2, avec et sans F4
    lines.append(f"- partial η² of the model of 10.2 (depends on the ANOVA model, not to be reported alone): F = {gp.get('C(F)', np.nan):.3f}, "
                 f"H = {gp.get('C(H)', np.nan):.3f}; without F4: F = {g2.get('C(F)', np.nan):.3f}, H = {g2.get('C(H)', np.nan):.3f}.")
tm_mean = transf.groupby(["scaling", "train", "test"])["macro_f1"].mean()   # transfert moyen par mise à l'échelle
for ech, nom_ in (("source", "source scaling"), ("domain", "per-version scaling")):   # deux lectures du transfert
    if ech in tm_mean.index.get_level_values(0):                     # variante calculée
        lines.append(f"- Transfer, {nom_} (train→test): "          # phrase
                     + "; ".join(f"{a}→{b} {tm_mean[(ech, a, b)]:.3f}" for a in V for b in V if (ech, a, b) in tm_mean.index) + ".")
floor = transf.groupby("test")["constant_floor_f1"].mean()           # meilleure prédiction constante par version cible
lines.append("- Transfer floor (always predict the same family): " + ", ".join(f"{b} {floor[b]:.3f}" for b in V if b in floor.index) + ".")
if len(cross):                                                       # recouvrement disponible
    jp = cross["jaccard_between_versions"].groupby(level="pair").mean()   # Jaccard moyen par paire
    lines.append("- Overlap of selected features (Jaccard, aligned names): " + ", ".join(f"{p} {x:.2f}" for p, x in jp.items()) + ".")   # phrase
if len(abl_tbl):                                                     # ablation disponible
    for (v, m), r in abl_tbl.xs("without suspects", level="feature_set").iterrows():   # chute sans les features soupçonnées
        solo, tout = abl_tbl.loc[(v, m, "suspects only"), "macro_f1"], abl_tbl.loc[(v, m, "all_features"), "macro_f1"]   # elles seules, et toutes
        lines.append(f"- Ablation {v}/{m}: without IAT/Number/Weight, median gap {r['delta_median']:+.2f} pts (from {r['delta_min']:+.2f} to "   # phrase
                     f"{r['delta_max']:+.2f} depending on the seed); with them alone Macro-F1 = {solo:.3f}, versus {tout:.3f} with all features.")
if len(noise_tbl):                                                   # analyse des étiquettes par capture disponible (13.3)
    for v, t in noise_tbl.groupby("version"):                        # pour chaque version avec adresses IP
        a, b = t[t.family != "Benign"], t[t.family == "Benign"]    # familles d'attaque, classe bénigne
        lines.append(f"- Capture-level labels, {v}: from {a.external_flows_pct.min():.0f} to {a.external_flows_pct.max():.0f} % of flows labelled "   # phrase
                     f"'attack' have an endpoint outside the local network"
                     + (f" (Benign: {b.external_flows_pct.iloc[0]:.0f} %)." if len(b) else "."))
    for (v, m), r in sens_tbl.iterrows():                            # sensibilité de la Macro-F1 à l'étiquetage
        lines.append(f"- Sensitivity {v}/{m}: Macro-F1 {r[('capture_labels', 'mean')]:.3f} with capture labels, "
                     f"{r[('without_external_flows', 'mean')]:.3f} without external flows of attack captures, "
                     f"{r[('external_as_benign', 'mean')]:.3f} when relabelling them Benign.")
retagged = [v for v in V if PROTO[v] != "3way-sc"]                   # versions dont les données ont changé depuis les premiers résultats
if retagged:                                                         # à signaler dans la synthèse
    lines.append(f"- Data changed since the first results for {retagged}: their runs carry protocol {[PROTO[v] for v in retagged]}.")

summary = "\n".join(lines)                                           # synthèse en texte
noms = ", ".join(f"{v} = {VERSIONS[v]['title']}" for v in V)           # versions comparées
draft = f"""### Key results ({'DEMO — synthetic data' if DEMO else 'real data'})

Versions: {noms}. Common scope: {COMMON_SCOPE}.

{summary}

### Draft conclusion

Across three releases of the same CIC IoT captures (CICIoT2023 with 46 features, CICIoT2023 per-capture CSV with
39 features, and the CICFlowMeter re-extraction of CIC IoT-DIAD 2024), we measured what makes Macro-F1 vary:
the dataset version, the model, the feature subset and the tuning. [State the variance shares:
do version and model weigh more than features and tuning combined?] [State the result on features:
does no selection regime beat the full set, and does this cost exceed the gain from tuning?]
[State whether the version × features interaction is notable: does the value of a selection depend on the version?]
The A1/A2 comparison concerns two feature computations of the same packet windows; the ablation of IAT/Number/Weight
and table 4.3 indicate [which part of the A1/A2 gap comes from columns that trace the capture or the computation window
rather than the traffic]. The A2/B comparison changes the extractor and the unit of observation (flow) with fixed captures;
analysis 13.3 indicates [which part of the gap comes from capture-level labelling]. Transfer between versions
[does it remain weak once each version is rescaled on its own?]. Practical recommendation: always report
the exact version (files), the extractor, the split, the tuning budget and the attack scope.

### Threats to validity (to be completed)

- Reduced scope: only captures present in A2 and B are kept, A1 is filtered by attack; families
  therefore contain only part of their attacks, and results are not comparable with those published on the full dataset.
- Incomplete versions: number of files read per version above; rare A1 classes may stay below the FLOOR.
- Labels at capture granularity (file name for A2 and B): background traffic of an attack capture
  carries the attack label (13.3).
- Random split: rows of the same capture are in train and test; A1, merged, allows no other split (see R1, R6).
- Nature of some columns (IAT, Number, Weight) tied to processing rather than traffic (4.3, 13.2).
- 46 / 39 feature gap between CICIoT2023 releases not documented by CIC: measured in 1.4 and 4.1, not explained.
- MERGED_CSV discarded: same columns as the per-capture CSV, rows shuffled (4.2).
- Selection F1-F3 computed on the training set of each seed and reused for the final model (train + validation);
  a single size k = {K_FEATURES}, which is not the same fraction of features in each version (see R5).
- Approximate correspondence of aligned features (different definitions and units): see both transfer scalings.
- Fixed tuning budget ({N_TRIALS} trials on {HPO_MAX_ROWS} training rows): measured tunability depends on this budget
  and on this subsample, where rare classes may have only a few dozen rows (see R4).
- {len(SEEDS)} seeds: they vary the split and initialisation, not the sample of each version;
  pairwise version tests lack the power to conclude (9.1; see R2, R3).
"""                                                                  # brouillon à relire et réécrire
(OUT / "conclusion_draft.md").write_text(draft)                  # sauvegarde
# (affichage Markdown remplacé par print dans la version script)
show(Markdown(draft))                                                      # affichage


# **Étape 15.2 — Inventaire des sorties.**
# *Ce que fait la cellule :* liste tous les tableaux, figures et fichiers produits, pour les retrouver au moment d'écrire.

# ============================================================================
# Cellule 84
# ============================================================================
# 15.2 Inventaire des sorties pour l'article
for p in sorted((OUT).rglob("*")):                                   # tous les fichiers produits
    if p.is_file() and p.suffix in (".csv", ".png", ".md", ".json"):  # tableaux, figures, textes, configuration
        print(p)                                                     # chemin

# =============================================================================
# 16. ANALYSES DE ROBUSTESSE POUR UNE REVUE Q1
# =============================================================================
# Chaque module enregistre ses résultats dans outputs/results/robust_*.csv ; relancer le script les relit
# (sauf --recompute-robust). Aucun module ne modifie runs.csv ni les résultats des sections 8 à 15.
import gc
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import f1_score, recall_score
from statsmodels.stats.multitest import multipletests

_mods = {m.strip() for m in ARGS.robust.split(",") if m.strip()}
if "all" in _mods:
    _mods |= {"split", "composition", "stats", "k", "leakage", "learning", "figures", "iat"}
ROBUST = set() if "none" in _mods else _mods
print("\n" + "=" * 80 + f"\n16. Robustness analyses: {sorted(ROBUST) or 'none'}\n" + "=" * 80)

ROB_MODELS = [m for m in ("rf", "lgbm") if m in MODELS] or MODELS[:1]   # arbres : rapides et sensibles aux raccourcis
ROB_SEEDS = list(SEEDS)                                                 # mêmes graines que la boucle
ROB_SEEDS_SHORT = ROB_SEEDS[:3]                                         # modules plus coûteux
ROB_CAP_PER_ATTACK = 300 if DEMO else 3_000                             # R2 : lignes par attaque et par version (plafond)
ROB_K_GRID = [3, 5, 10, 15, 20, 30]                                     # R5 : tailles de sélection testées (+ toutes)
ROB_FRACTIONS = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]                       # R7 : fractions du jeu d'ajustement
ROB_NN_TRAIN, ROB_NN_TEST = (2_000, 500) if DEMO else (60_000, 6_000)   # R6 : tailles pour le plus proche voisin
ROB_HPO_TRIALS = 4 if DEMO else 20                                      # R4 : essais sur le train complet
ROB_HPO_MODELS = [m for m in ("lgbm",) if m in MODELS] or ROB_MODELS[:1]
ROB_HPO_SEEDS = ROB_SEEDS[:2]
RES = OUT / "results"
PALETTE = {"A1": "#4c72b0", "A2": "#dd8452", "B": "#55a868", "A1 without IAT/Number/Weight": "#8fb0e0",
           "B local flows": "#a6d8a8"}


def enc(y):
    le = LabelEncoder().fit(y)
    return le, le.transform(y)


def fit_predict(model, X, y_enc, fit_idx, te_idx, cols, seed, params=None):
    """Protocol pipeline (imputation, class weights...), fitted on fit_idx, evaluated on te_idx."""
    pipe = make_pipeline(model, "F0_all", params or {}, seed, len(cols))
    pipe.fit(X.iloc[fit_idx][cols], y_enc[fit_idx])
    return pipe.predict(X.iloc[te_idx][cols])


def random_split(y_enc, seed):
    """Stratified 70/15/15 row split, independent of SPLIT_MODE."""
    idx = np.arange(len(y_enc))
    trva, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y_enc, random_state=seed)
    tr, va = train_test_split(trva, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=y_enc[trva], random_state=seed)
    return tr, va, te


def capture_split(meta, seed):
    """Capture-level split, family by family: each capture goes entirely to train, validation or test.
    Families with 2 captures: one in test, the other in train + validation (row split).
    Families with 1 capture: row split (flagged: the test set is not independent there)."""
    rng = np.random.default_rng(seed)
    files, fam = meta["source_file"].to_numpy(), meta["family"].to_numpy()
    tr, va, te, info = [], [], [], []
    for f in sorted(np.unique(fam)):
        idx = np.where(fam == f)[0]
        sizes = pd.Series(files[idx]).value_counts()
        caps = list(sizes.index); rng.shuffle(caps)
        n = len(idx)
        if len(caps) >= 3:
            te_c, va_c, acc = [], [], 0
            for c in caps[:-2]:                                          # au moins 2 captures restent (val, train)
                if acc >= TEST_SIZE * n and te_c: break
                te_c.append(c); acc += sizes[c]
            rest = [c for c in caps if c not in te_c]
            acc = 0
            for c in rest[:-1]:                                          # au moins 1 capture reste en train
                if acc >= VAL_SIZE * n and va_c: break
                va_c.append(c); acc += sizes[c]
            tr_c = [c for c in rest if c not in va_c]
            pick = lambda cs: idx[np.isin(files[idx], cs)]
            tr.append(pick(tr_c)); va.append(pick(va_c)); te.append(pick(te_c)); mode = "capture"
        elif len(caps) == 2:
            te_c = caps[0]; t = idx[files[idx] == te_c]; o = idx[files[idx] != te_c]
            a, b = train_test_split(o, test_size=VAL_SIZE / (1 - TEST_SIZE), random_state=seed)
            tr.append(a); va.append(b); te.append(t); mode = "capture (row-level validation)"
        else:
            a, t = train_test_split(idx, test_size=TEST_SIZE, random_state=seed)
            a, b = train_test_split(a, test_size=VAL_SIZE / (1 - TEST_SIZE), random_state=seed)
            tr.append(a); va.append(b); te.append(t); mode = "row (single capture)"
        info.append(dict(family=f, captures=len(caps), n_rows=n, mode=mode,
                         test_share=len(te[-1]) / n, train_share=len(tr[-1]) / n))
    cat = lambda L: np.concatenate(L) if L else np.array([], int)
    return cat(tr), cat(va), cat(te), pd.DataFrame(info)


def boot_mean_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2: return (np.nan, np.nan)
    m = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


CAP_VERSIONS_ROB = [v for v in V if has_captures(v)]                    # versions découpées par capture (A2, B)


# -----------------------------------------------------------------------------
# R1. Découpage par capture contre découpage aléatoire
# -----------------------------------------------------------------------------
if "split" in ROBUST and CAP_VERSIONS_ROB:
    print("\n[R1] Capture-level split versus random split")
    R1_STORE = UnitStore("R1_split", {"models": ROB_MODELS, "seeds": ROB_SEEDS, "test": TEST_SIZE, "val": VAL_SIZE})
    feas = []
    for v in CAP_VERSIONS_ROB:
        X, y, meta = DATA[v]; le, y_enc = enc(y); cols = list(X.columns)
        for s in ROB_SEEDS:
            tr, va, te, info = capture_split(meta, s)                    # rapide : toujours recalculé
            if s == ROB_SEEDS[0]:
                feas.append(info.assign(version=v))
            todo_sp = [sp for sp in ("random", "capture") if not all(R1_STORE.has(v, s, sp, m) for m in ROB_MODELS)]
            if not todo_sp: continue
            splits = {"random": random_split(y_enc, s), "capture": (tr, va, te)}
            for sp in todo_sp:
                tr_, va_, te_ = splits[sp]
                fit_idx = np.concatenate([tr_, va_])
                for model in ROB_MODELS:
                    if R1_STORE.has(v, s, sp, model): continue
                    rows = []
                    if len(np.unique(y_enc[fit_idx])) < len(le.classes_):
                        print(f"   {v}/{sp}/seed {s}: a family is missing from train, skipped")
                    else:
                        pred = fit_predict(model, X, y_enc, fit_idx, te_, cols, s)
                        rec = recall_score(y_enc[te_], pred, average=None, labels=np.arange(len(le.classes_)), zero_division=0)
                        rows.append(dict(version=v, split=sp, model=model, seed=s, n_test=len(te_),
                                         macro_f1=f1_score(y_enc[te_], pred, average="macro"),
                                         **{f"recall_{c}": r for c, r in zip(le.classes_, rec)}))
                    R1_STORE.add((v, s, sp, model), rows)
        print(f"   {v} done")
    R1_STORE.report()
    r1 = R1_STORE.frame()
    pd.concat(feas).to_csv(OUT / "tables" / "R1b_capture_split_feasibility.csv", index=False)
    feas_f = OUT / "tables" / "R1b_capture_split_feasibility.csv"
    if feas_f.exists():
        print("Feasibility of the capture-level split (seed 0):"); show(pd.read_csv(feas_f).round(3))
    t = r1.groupby(["version", "model", "split"])["macro_f1"].agg(["mean", "std"]).unstack("split")
    piv1 = r1.pivot_table(index=["version", "model", "seed"], columns="split", values="macro_f1")
    gap = (piv1["random"] - piv1["capture"]).groupby(level=["version", "model"])
    t[("gap", "pts")] = 100 * gap.mean(); t[("gap", "CI_low")] = [100 * boot_mean_ci(g)[0] for _, g in gap]
    t[("gap", "CI_high")] = [100 * boot_mean_ci(g)[1] for _, g in gap]
    t.to_csv(OUT / "tables" / "R1_capture_vs_random_split.csv"); show(t.round(4))
    print("Reading: a positive gap = the random split inflates the score (neighbouring rows of the same capture on both sides).")
    if HAS_MPL:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
        ax = axes[0]; labs = []
        for i, ((v, m), g) in enumerate(r1.groupby(["version", "model"])):
            for j, (sp, col) in enumerate((("random", "#4c72b0"), ("capture", "#c44e52"))):
                x = g[g.split == sp]["macro_f1"]
                ax.scatter(np.full(len(x), i + (j - 0.5) * 0.25), x, color=col, s=18, alpha=0.8,
                           label=sp if i == 0 else None)
                ax.errorbar(i + (j - 0.5) * 0.25, x.mean(), yerr=x.std(), color=col, capsize=4, lw=1.5)
            labs.append(f"{v}\n{m}")
        ax.set_xticks(range(len(labs)), labs); ax.set_ylabel("Macro-F1 (test)"); ax.legend(frameon=False)
        ax.set_title("R1 · Random vs capture-level split (F0, H0)", fontsize=10)
        rc = [c for c in r1.columns if c.startswith("recall_")]
        dd = (r1[r1.split == "random"].groupby(["version", "model"])[rc].mean()
              - r1[r1.split == "capture"].groupby(["version", "model"])[rc].mean()) * 100
        dd.columns = [c.replace("recall_", "") for c in dd.columns]
        im = axes[1].imshow(dd.values, cmap="RdBu_r", vmin=-max(5, np.nanmax(abs(dd.values))), vmax=max(5, np.nanmax(abs(dd.values))), aspect="auto")
        axes[1].set_xticks(range(dd.shape[1]), dd.columns, rotation=40, ha="right")
        axes[1].set_yticks(range(dd.shape[0]), [f"{a} · {b}" for a, b in dd.index])
        for i in range(dd.shape[0]):
            for j in range(dd.shape[1]):
                if np.isfinite(dd.values[i, j]):
                    axes[1].text(j, i, f"{dd.values[i, j]:+.0f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=axes[1], label="recall random − capture (points)")
        axes[1].set_title("Recall inflation per family", fontsize=10)
        fig.tight_layout(); save(fig, "figR1_capture_split")


# -----------------------------------------------------------------------------
# R2. Composition contrôlée et décomposition de l'écart entre versions
# -----------------------------------------------------------------------------
def variant_frames():
    """Variants compared, each with cleaned (X, meta); same canonical fine label everywhere."""
    out = {}
    for v in V:
        X, y, meta = DATA[v]
        out[v] = (X, meta)
        low = {c.lower(): c for c in X.columns}
        sus = [low[s.lower()] for s in SUSPECT_FEATURES if s.lower() in low]
        if sus:
            out[f"{v} without IAT/Number/Weight"] = (X.drop(columns=sus), meta)
        ext = external_mask(v)
        if ext is not None:
            keep = ~(ext & (meta["family"].to_numpy() != "Benign"))   # flux externes des captures d'attaque retirés
            left = meta.loc[keep, "orig_label"].map(canon_label).value_counts()
            need = meta["orig_label"].map(canon_label).unique()
            if all(left.get(k, 0) >= 20 for k in need):
                out[f"{v} flux locaux"] = (X[keep].reset_index(drop=True), meta[keep].reset_index(drop=True))
            else:
                print(f"   {v} local flows not kept: too few local flows for "
                      f"{[k for k in need if left.get(k, 0) < 20][:6]} (check prefix {LOCAL_PREFIX})")
    return out


def variant_base(name):
    return name.split(" ")[0]


if "composition" in ROBUST:
    print("\n[R2] Controlled composition (same attacks, same counts per attack)")
    VAR = variant_frames()
    _pref = ["A1", "A1 without IAT/Number/Weight", "A2", "A2 without IAT/Number/Weight", "B local flows", "B"]
    order_var = [n for n in _pref if n in VAR] + [n for n in VAR if n not in _pref]
    canon = {n: VAR[n][1]["orig_label"].map(canon_label) for n in VAR}
    labels = sorted(set.intersection(*[set(c.unique()) for c in canon.values()]))
    n_k = {k: int(min([ROB_CAP_PER_ATTACK] + [int((canon[n] == k).sum()) for n in VAR])) for k in labels}
    n_k = {k: n for k, n in n_k.items() if n >= 20}
    if len({family_of(k) for k in n_k}) < 2:
        print("   R2 impossible: fewer than two families common to all variants."); ROBUST.discard("composition")
if "composition" in ROBUST:
    comp = pd.DataFrame({"attack": list(n_k), "family": [family_of(k) for k in n_k], "rows_per_version": list(n_k.values())})
    comp.to_csv(OUT / "tables" / "R2b_controlled_composition.csv", index=False)
    print(f"   {len(n_k)} attacks, {sum(n_k.values()):,} rows per variant and per seed")
    R2_STORE = UnitStore("R2_composition", {"models": ROB_MODELS, "seeds": ROB_SEEDS, "n_k": n_k,
                                             "variants": order_var, "aligned": common, "local_prefix": LOCAL_PREFIX})
    for s in ROB_SEEDS:
        for name in order_var:
            if all(R2_STORE.has(s, name, fs, m) for fs in ("F0_all", "F4_aligned") for m in ROB_MODELS): continue
            rng = np.random.default_rng(stable_hash(1000 + s, name))    # échantillon propre à (graine, variante) : reprise déterministe
            X, meta = VAR[name]
            idx = np.concatenate([rng.choice(np.where(canon[name].to_numpy() == k)[0], size=n, replace=False)
                                  for k, n in n_k.items()])
            Xs, ms = X.iloc[idx].reset_index(drop=True), meta.iloc[idx].reset_index(drop=True)
            le, y_enc = enc(make_target(ms))
            tr, va, te = random_split(y_enc, s); fit_idx = np.concatenate([tr, va])
            base_v = variant_base(name)
            sets = {"F0_all": list(Xs.columns),
                    "F4_aligned": [ALIGNED[c][base_v] for c in common if ALIGNED[c][base_v] in Xs.columns]}
            for fs, cols in sets.items():
                for model in ROB_MODELS:
                    if R2_STORE.has(s, name, fs, model): continue
                    pred = fit_predict(model, Xs, y_enc, fit_idx, te, cols, s)
                    R2_STORE.add((s, name, fs, model), [dict(variant=name, F=fs, model=model, seed=s, n=len(idx), n_features=len(cols),
                                                             macro_f1=f1_score(y_enc[te], pred, average="macro"))])
        print(f"   seed {s} done")
    R2_STORE.report()
    r2 = R2_STORE.frame()
    t2 = r2.groupby(["F", "model", "variant"])["macro_f1"].agg(["mean", "std"]).round(4)
    t2.to_csv(OUT / "tables" / "R2_controlled_composition.csv"); show(t2)
    # écarts entre versions : non contrôlés (boucle 8.1, F0 + H0) contre contrôlés
    gap_rows = []
    for model in ROB_MODELS:
        base = runs[(runs.model == model) & (runs.F == "F0_all") & (runs.H == "H0_default")]
        ctl = r2[(r2.model == model) & (r2.F == "F0_all")]
        for a, b in PAIRS:
            xa, xb = base[base.version == a].macro_f1, base[base.version == b].macro_f1
            ca, cb = ctl[ctl.variant == a].macro_f1, ctl[ctl.variant == b].macro_f1
            if len(ca) and len(cb):
                lo, hi = boot_diff_ci(ca, cb)
                gap_rows.append(dict(model=model, pair=f"{a}-{b}", gap_uncontrolled=xa.mean() - xb.mean() if len(xa) and len(xb) else np.nan,
                                     gap_controlled=ca.mean() - cb.mean(), CI_low=lo, CI_high=hi, delta_cliff=cliffs_delta(ca, cb)))
    gaps2 = pd.DataFrame(gap_rows); gaps2.to_csv(OUT / "tables" / "R2c_controlled_vs_uncontrolled_gaps.csv", index=False)
    show(gaps2.round(4))
    print("Reading: if the controlled gap stays close to the uncontrolled one, it comes neither from class priors nor from the mix "
          "of attacks within each family; the chain A1 -> A1 without IAT/Number/Weight -> A2 -> B local flows -> B attributes the gap.")
    if HAS_MPL:
        fig, axes = plt.subplots(1, len(ROB_MODELS), figsize=(6.2 * len(ROB_MODELS), 4.2), squeeze=False)
        for ax, model in zip(axes[0], ROB_MODELS):
            for fs, ls, mk in (("F0_all", "-", "o"), ("F4_aligned", "--", "s")):
                g = r2[(r2.model == model) & (r2.F == fs)].groupby("variant")["macro_f1"]
                mu = g.mean().reindex(order_var); sd = g.std().reindex(order_var)
                ax.errorbar(range(len(order_var)), mu, yerr=sd, ls=ls, marker=mk, capsize=3,
                            label="all features" if fs == "F0_all" else f"{len(common)} aligned notions")
            ax.set_xticks(range(len(order_var)), [n.replace(" ", "\n", 1) for n in order_var], fontsize=8)
            ax.set_ylabel("Macro-F1 (test)"); ax.set_title(f"R2 · controlled composition — {model}", fontsize=10)
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); save(fig, "figR2_gap_decomposition")
        if len(gaps2):
            fig, ax = plt.subplots(figsize=(7, 0.45 * len(gaps2) + 1.2))
            lab = gaps2.model + " · " + gaps2.pair; yy = np.arange(len(gaps2))
            ax.scatter(100 * gaps2.gap_uncontrolled, yy, marker="o", color="#9aa5b1", label="uncontrolled (loop 8.1)")
            ax.errorbar(100 * gaps2.gap_controlled, yy, xerr=[100 * (gaps2.gap_controlled - gaps2.CI_low), 100 * (gaps2.CI_high - gaps2.gap_controlled)],
                        fmt="D", color="#c44e52", capsize=3, label="controlled composition (95% CI)")
            ax.axvline(0, color="black", lw=0.6); ax.set_yticks(yy, lab); ax.invert_yaxis()
            ax.set_xlabel("Macro-F1 gap between versions (points)"); ax.legend(frameon=False, fontsize=8)
            ax.set_title("R2 · Does the gap between versions survive controlling the composition?", fontsize=10)
            save(fig, "figR2b_controlled_gaps")


# -----------------------------------------------------------------------------
# R3. Statistiques sans pseudo-réplication
# -----------------------------------------------------------------------------
if "stats" in ROBUST and len(runs):
    print("\n[R3] Mixed model, bootstrap CIs of variance shares, tuning equivalence, Nemenyi")
    d3 = runs.rename(columns={"version": "V", "model": "M"}).copy()
    d3["logit_f1"] = np.log(d3.macro_f1.clip(1e-4, 1 - 1e-4) / (1 - d3.macro_f1.clip(1e-4, 1 - 1e-4)))
    d3["rank_f1"] = d3.macro_f1.rank(pct=True)
    d3["block"] = d3.V.astype(str) + "_s" + d3.seed.astype(str)        # même découpage = mêmes données de test
    form = "{y} ~ (C(V) + C(F) + C(H) + C(M)) ** 2"
    # Remarque : des tests de Wald à erreurs robustes par grappe ne sont pas valides ici (15 grappes au plus,
    # moins que le nombre de contraintes des interactions) : l'inférence repose sur le bootstrap des graines (c),
    # l'équivalence (d) et les rangs de Nemenyi.
    # (b) modèle mixte : part de variance due au bloc (découpage)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mm = smf.mixedlm(form.format(y="logit_f1"), data=d3, groups=d3["block"]).fit(reml=True, method="lbfgs")
        var_bloc, var_res = float(mm.cov_re.iloc[0, 0]), float(mm.scale)
        icc = var_bloc / (var_bloc + var_res)
        pd.DataFrame([dict(block_variance=var_bloc, residual_variance=var_res, ICC=icc, n_blocks=d3.block.nunique())]) \
            .to_csv(OUT / "tables" / "R3b_mixed_model_icc.csv", index=False)
        print(f"Mixed model (logit Macro-F1, random intercept per block): ICC = {icc:.3f} "
              f"({'runs sharing a split are not independent' if icc > 0.05 else 'weak within-block dependence'}).")
    except Exception as e:
        print("   Mixed model not estimated:", e)
    # (c) parts de variance : échelle brute, logit, rangs ; IC par bootstrap des graines
    def shares(data, y):
        a = anova_lm(smf.ols(form.format(y=y), data=data).fit(), typ=2)
        tot = float(((data[y] - data[y].mean()) ** 2).sum())
        return a["sum_sq"] / tot
    base_sh = pd.DataFrame({y: shares(d3, y) for y in ("macro_f1", "logit_f1", "rank_f1")})
    B3 = 60 if DEMO else 400
    _runs_fp = hashlib.sha1(pd.util.hash_pandas_object(d3[["V", "F", "H", "M", "seed", "macro_f1"]], index=False).values.tobytes()).hexdigest()[:10]
    _bfile = OUT / "cache" / "units" / f"R3_bootstrap_{_runs_fp}_{B3}.csv"
    if _bfile.exists() and not recompute("R3"):
        boots = pd.read_csv(_bfile); print(f"  [cache R3] bootstrap reused -> {_bfile.name}")
    else:
        rng3 = np.random.default_rng(GLOBAL_SEED); boots = []
        seeds_by_v = {v: sorted(d3[d3.V == v].seed.unique()) for v in d3.V.unique()}
        for b in range(B3):
            parts = []
            for v, ss in seeds_by_v.items():
                for j, s in enumerate(rng3.choice(ss, size=len(ss), replace=True)):
                    parts.append(d3[(d3.V == v) & (d3.seed == s)].assign(seed=j))
            boots.append(shares(pd.concat(parts, ignore_index=True), "macro_f1"))
        boots = pd.DataFrame(boots); _bfile.parent.mkdir(parents=True, exist_ok=True); boots.to_csv(_bfile, index=False)
    sh = base_sh.copy()
    sh["CI_low"], sh["CI_high"] = boots.quantile(0.025), boots.quantile(0.975)
    sh = sh.sort_values("macro_f1", ascending=False)
    sh.to_csv(OUT / "tables" / "R3c_variance_shares_CI.csv"); print("Shares of total variance (raw, logit, ranks) and 95% CI (seed bootstrap):"); show((100 * sh).round(2))
    # (d) équivalence du réglage (TOST, marge ±1 point) : H2 contre H0, apparié par modèle x graine
    MARGIN = 0.01
    tost_rows = []
    piv3 = runs.pivot_table(index=["version", "F", "model", "seed"], columns="H", values="macro_f1")
    for (v, F), g in piv3.groupby(level=["version", "F"]):
        for Hx in [h for h in H_REGIMES if h != "H0_default" and h in g.columns]:
            dlt = (g[Hx] - g["H0_default"]).dropna().to_numpy()
            if len(dlt) < 3: continue
            se = dlt.std(ddof=1) / np.sqrt(len(dlt)); dfree = len(dlt) - 1
            if se == 0: se = 1e-12
            p_lo = stats.t.sf((dlt.mean() + MARGIN) / se, dfree); p_hi = stats.t.cdf((dlt.mean() - MARGIN) / se, dfree)
            tost_rows.append(dict(version=v, F=F, H=Hx, n_blocks=len(dlt), delta_pts=100 * dlt.mean(),
                                  CI90_low=100 * (dlt.mean() - stats.t.ppf(0.95, dfree) * se),
                                  CI90_high=100 * (dlt.mean() + stats.t.ppf(0.95, dfree) * se),
                                  p_TOST=max(p_lo, p_hi)))
    tost = pd.DataFrame(tost_rows)
    if len(tost):
        tost["p_TOST_holm"] = multipletests(tost.p_TOST, method="holm")[1]
        tost["equivalent_±1pt"] = tost.p_TOST_holm < 0.05
        tost.to_csv(OUT / "tables" / "R3d_tuning_equivalence_TOST.csv", index=False)
        print("Tuning equivalence (TOST, ±1 point margin, blocks = model × seed, Holm):"); show(tost.round(4))
    if HAS_MPL:
        fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(sh) + 1.2))
        nm = [nom_terme(t) for t in sh.index]; yy = np.arange(len(sh))
        ax.barh(yy, 100 * sh.macro_f1, color="#4c72b0", xerr=[100 * (sh.macro_f1 - sh.CI_low).clip(lower=0), 100 * (sh.CI_high - sh.macro_f1).clip(lower=0)],
                capsize=3, label="raw scale (95% CI)")
        ax.scatter(100 * sh.logit_f1, yy, marker="D", color="#c44e52", zorder=3, label="logit scale")
        ax.scatter(100 * sh.rank_f1, yy, marker="|", s=200, color="black", zorder=3, label="ranks")
        ax.set_yticks(yy, nm); ax.invert_yaxis(); ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlabel("Share of total Macro-F1 variance (%, symlog scale)"); ax.legend(frameon=False, fontsize=8)
        ax.set_title("R3 · Variance shares: uncertainty and sensitivity to scale", fontsize=10)
        save(fig, "figR3_variance_shares_CI")
        if len(tost):
            fig, axes = plt.subplots(1, len(RV), figsize=(4.4 * len(RV), 3.6), sharex=True, squeeze=False)
            for ax, v in zip(axes[0], RV):
                g = tost[tost.version == v].reset_index(drop=True)
                for i, r in g.iterrows():
                    col = "#55a868" if r["equivalent_±1pt"] else "#c44e52"
                    ax.errorbar(r.delta_pts, i, xerr=[[r.delta_pts - r.CI90_low], [r.CI90_high - r.delta_pts]], fmt="o", color=col, capsize=3)
                ax.axvspan(-100 * MARGIN, 100 * MARGIN, color="#55a868", alpha=0.12)
                ax.axvline(0, color="black", lw=0.6)
                ax.set_yticks(range(len(g)), g.F + " · " + g.H.str.replace("_", " "), fontsize=7); ax.invert_yaxis()
                ax.set_title(f"{v}: tuned − defaults (90% CI)", fontsize=9); ax.set_xlabel("Macro-F1 points")
            fig.suptitle("R3 · Tuning equivalence (green = equivalent within ±1 point, TOST + Holm)", fontsize=10)
            fig.tight_layout(); save(fig, "figR3b_tuning_equivalence")
        # Rangs moyens des configurations F x H par version (blocs = modèle x graine), barre = distance critique de Nemenyi
        nconf = len(F_REGIMES) * len(H_REGIMES)
        fig, axes = plt.subplots(1, len(RV), figsize=(4.3 * len(RV), 0.3 * nconf + 1.6), squeeze=False)
        for ax, v in zip(axes[0], RV):
            pv = piv.loc[v].dropna()
            if len(pv) < 3: ax.axis("off"); continue
            rk = pv.rank(axis=1, ascending=False).mean().sort_values()
            kq = len(rk); cd = stats.studentized_range.ppf(0.95, kq, np.inf) / np.sqrt(2) * np.sqrt(kq * (kq + 1) / (6 * len(pv)))
            yy = np.arange(kq); best = rk.values[0]
            cols = ["#4c72b0" if r - best <= cd else "#9aa5b1" for r in rk.values]
            ax.scatter(rk.values, yy, color=cols, zorder=3)
            ax.axvspan(best, best + cd, color="#4c72b0", alpha=0.10)
            ax.set_yticks(yy, [f"{c[0]} · {c[1].split('_')[0]}" for c in rk.index], fontsize=7); ax.invert_yaxis()
            ax.set_xlabel("mean rank (1 = best)")
            ax.set_title(f"{v}: {len(pv)} blocks, CD = {cd:.2f}", fontsize=9)
        fig.suptitle("R3 · Mean ranks of F × H configurations (blue = not distinguishable from the best, Nemenyi)", fontsize=10)
        fig.tight_layout(); save(fig, "figR3c_nemenyi_FxH")


# -----------------------------------------------------------------------------
# R4. Échelle du réglage : sous-échantillon de 20 000 lignes contre train complet (optionnel)
# -----------------------------------------------------------------------------
if "hpo" in ROBUST and len(runs):
    print("\n[R4] Tuning on the full training set versus subsample")
    R4_STORE = UnitStore("R4_hpo_scale", {"models": ROB_HPO_MODELS, "seeds": ROB_HPO_SEEDS, "trials": ROB_HPO_TRIALS})
    _keep = (HPO_MAX_ROWS, N_TRIALS)
    try:
        HPO_MAX_ROWS, N_TRIALS = 10 ** 12, ROB_HPO_TRIALS
        for v in RV:
            X, y, meta = DATA[v]; le, y_enc = enc(y); cols = list(X.columns)
            for s in ROB_HPO_SEEDS:
                if all(R4_STORE.has(v, s, m) for m in ROB_HPO_MODELS): continue
                tr, va, te = three_way_split(y_enc, meta, s)
                for model in ROB_HPO_MODELS:
                    if R4_STORE.has(v, s, model): continue
                    t0 = time.perf_counter()
                    params, raw = tune(model, "F0_all", X.iloc[tr], y_enc[tr], X.iloc[va], y_enc[va], s, "tpe",
                                       f"{v}|F0_all|H2full|{model}|{s}|{TASK}|{SPLIT_MODE}|{PROTO[v]}-{IMBALANCE}")
                    pred = fit_predict(model, X, y_enc, np.concatenate([tr, va]), te, cols, s, params)
                    R4_STORE.add((v, s, model), [dict(version=v, model=model, seed=s, tuning="H2 full train",
                                                      macro_f1=f1_score(y_enc[te], pred, average="macro"), duration_s=time.perf_counter() - t0,
                                                      params=json.dumps(raw, default=str))])
            print(f"   {v} done")
    finally:
        HPO_MAX_ROWS, N_TRIALS = _keep
    R4_STORE.report()
    r4 = R4_STORE.frame()
    ref4 = runs[(runs.F == "F0_all") & runs.model.isin(r4.model.unique()) & runs.seed.isin(r4.seed.unique())]
    cmp4 = pd.concat([ref4.assign(tuning=ref4.H.map({"H0_default": "H0 defaults", "H1_random": "H1 (subsample)", "H2_tpe": "H2 (subsample)"}))
                      [["version", "model", "seed", "tuning", "macro_f1"]], r4[["version", "model", "seed", "tuning", "macro_f1"]]])
    t4 = cmp4.groupby(["version", "model", "tuning"])["macro_f1"].agg(["mean", "std"]).round(4)
    t4.to_csv(OUT / "tables" / "R4_tuning_scale.csv"); show(t4)
    if HAS_MPL:
        order4 = ["H0 defaults", "H1 (subsample)", "H2 (subsample)", "H2 full train"]
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, (v, g) in enumerate(cmp4.groupby("version")):
            mu = g.groupby("tuning").macro_f1.mean().reindex(order4)
            ax.plot(range(len(order4)), mu.values, marker="o", label=v, color=PALETTE.get(v))
        ax.set_xticks(range(len(order4)), [o.replace(" (", "\n(") for o in order4], fontsize=8)
        ax.set_ylabel("Macro-F1 (test)"); ax.legend(frameon=False)
        ax.set_title(f"R4 · Is tuning underestimated? ({', '.join(ROB_HPO_MODELS)}, F0)", fontsize=10)
        save(fig, "figR4_tuning_scale")


# -----------------------------------------------------------------------------
# R5. Sensibilité à k : coût de la sélection selon la taille du sous-ensemble
# -----------------------------------------------------------------------------
if "k" in ROBUST:
    print("\n[R5] Sensitivity to k (F1 mutual information, F2 ExtraTrees)")
    R5_STORE = UnitStore("R5_k_sensitivity", {"models": ROB_MODELS, "seeds": ROB_SEEDS_SHORT, "k_grid": ROB_K_GRID,
                                              "sel_rows": SEL_MAX_ROWS})
    for v in V:
        X, y, meta = DATA[v]; le, y_enc = enc(y); cols = list(X.columns); p = len(cols)
        ks = sorted({k for k in ROB_K_GRID if k < p} | {p})
        for s in ROB_SEEDS_SHORT:
            if R5_STORE.has(v, s): continue                              # unité = (version, graine) : classement + tous les k
            tr, va, te = three_way_split(y_enc, meta, s); fit_idx = np.concatenate([tr, va])
            Xs, ys = X.iloc[tr], y_enc[tr]
            if len(Xs) > SEL_MAX_ROWS:
                Xs, _, ys, _ = train_test_split(Xs, ys, train_size=SEL_MAX_ROWS, stratify=ys, random_state=s)
            Xi = SimpleImputer(strategy="median").fit_transform(Xs)
            scores = {"F1_mi": mutual_info_classif(Xi, ys, random_state=s),
                      "F2_embedded": ExtraTreesClassifier(n_estimators=100, random_state=s, n_jobs=N_JOBS,
                                                          class_weight="balanced").fit(Xi, ys).feature_importances_}
            rows = []
            for sel_name, sc in scores.items():
                rank_cols = list(np.array(cols)[np.argsort(-sc)])
                for k in ks:
                    if sel_name == "F2_embedded" and k == p: continue    # identique à F1 pour k = p
                    kc = rank_cols[:k]
                    for model in ROB_MODELS:
                        pred = fit_predict(model, X, y_enc, fit_idx, te, kc, s)
                        rows.append(dict(version=v, selection=sel_name if k < p else "all_features", k=k, fraction=k / p,
                                         model=model, seed=s, macro_f1=f1_score(y_enc[te], pred, average="macro")))
            R5_STORE.add((v, s), rows)
        print(f"   {v} done")
    R5_STORE.report()
    r5 = R5_STORE.frame()
    t5 = r5.groupby(["version", "model", "selection", "k"])["macro_f1"].agg(["mean", "std"]).round(4)
    t5.to_csv(OUT / "tables" / "R5_k_sensitivity.csv"); show(t5)
    if HAS_MPL:
        fig, axes = plt.subplots(len(ROB_MODELS), 2, figsize=(11, 3.6 * len(ROB_MODELS)), squeeze=False)
        for r_, model in enumerate(ROB_MODELS):
            for c_, xvar in enumerate(("k", "fraction")):
                ax = axes[r_, c_]
                for v in V:
                    full = r5[(r5.version == v) & (r5.model == model) & (r5.selection == "all_features")].macro_f1.mean()
                    for sel_name, ls in (("F1_mi", "-"), ("F2_embedded", "--")):
                        g = r5[(r5.version == v) & (r5.model == model) & (r5.selection == sel_name)].groupby(xvar).macro_f1
                        ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().values, ls=ls, marker="o", ms=3,
                                    color=PALETTE.get(v), capsize=2, label=f"{v} · {sel_name}")
                    ax.axhline(full, color=PALETTE.get(v), lw=0.8, ls=":")
                if xvar == "k": ax.axvline(K_FEATURES, color="grey", lw=0.8); ax.set_xscale("log")
                ax.set_xlabel("k (features kept)" if xvar == "k" else "fraction of features kept")
                ax.set_ylabel(f"Macro-F1 ({model})")
                ax.set_title(f"R5 · {model}: selection by {'k' if xvar == 'k' else 'the fraction kept'} (dotted = all)", fontsize=9)
            axes[r_, 0].legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout(); save(fig, "figR5_k_sensitivity")


# -----------------------------------------------------------------------------
# R6. Audit de fuite par plus proche voisin
# -----------------------------------------------------------------------------
if "leakage" in ROBUST:
    print("\n[R6] Nearest neighbour: test -> train distance, random versus capture split")
    R6_STORE = UnitStore("R6_nearest_neighbour", {"n_train": ROB_NN_TRAIN, "n_test": ROB_NN_TEST, "seed": ROB_SEEDS[0]})
    dist_store = {}
    s = ROB_SEEDS[0]
    for v in V:
        X, y, meta = DATA[v]; le, y_enc = enc(y)
        sps = ["random"] + (["capture"] if v in CAP_VERSIONS_ROB else [])
        for sp in sps:
            dfile = R6_STORE.path.with_name(f"{R6_STORE.path.stem}_dist_{v}_{'random' if sp == 'random' else 'capture'}.npy")
            if R6_STORE.has(v, sp) and dfile.exists():
                dist_store[(v, sp)] = np.load(dfile); continue
            rng6 = np.random.default_rng(stable_hash(s, v, sp))
            tr, va, te = random_split(y_enc, s) if sp == "random" else capture_split(meta, s)[:3]
            fit_idx = np.concatenate([tr, va])
            fi = rng6.choice(fit_idx, size=min(ROB_NN_TRAIN, len(fit_idx)), replace=False)
            ti = rng6.choice(te, size=min(ROB_NN_TEST, len(te)), replace=False)
            prep = Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("qt", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=s))]).fit(X.iloc[fi])
            A, Bt = prep.transform(X.iloc[fi]), prep.transform(X.iloc[ti])
            dist, ind = NearestNeighbors(n_neighbors=1).fit(A).kneighbors(Bt)
            dist = dist[:, 0]; pred = y_enc[fi][ind[:, 0]]
            dist_store[(v, sp)] = dist; np.save(dfile, dist)
            if not R6_STORE.has(v, sp):
                R6_STORE.add((v, sp), [dict(version=v, split=sp, n_train=len(fi), n_test=len(ti),
                                            median_distance=float(np.median(dist)), near_duplicate_share=float((dist < 1e-3).mean()),
                                            macro_f1_1NN=f1_score(y_enc[ti], pred, average="macro"))])
        print(f"   {v} done")
    R6_STORE.report()
    r6 = R6_STORE.frame()
    r6.to_csv(OUT / "tables" / "R6_nearest_neighbour.csv", index=False); show(r6.round(4))
    print("Reading: a 1-NN almost as good as the best model, and frequent near-duplicates under the random split, "
          "indicate that the test set resembles the training set row by row; the gap with the capture split measures this proximity.")
    if HAS_MPL and dist_store:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for (v, sp), dd in sorted(dist_store.items()):
            xs = np.sort(np.log10(dd + 1e-6))
            axes[0].plot(xs, np.linspace(0, 1, len(xs)), color=PALETTE.get(v), ls="-" if sp == "random" else "--", label=f"{v} · {sp}")
        axes[0].set_xlabel("log10 distance to the nearest training neighbour (+1e-6)"); axes[0].set_ylabel("cumulative distribution")
        axes[0].legend(frameon=False, fontsize=8); axes[0].set_title("R6 · Test → train proximity", fontsize=10)
        pv6 = r6.pivot(index="version", columns="split", values="macro_f1_1NN")
        pv6.plot.bar(ax=axes[1], color={"random": "#4c72b0", "capture": "#c44e52"}, rot=0)
        axes[1].set_ylabel("1-NN Macro-F1"); axes[1].set_title("R6 · Is a nearest neighbour enough?", fontsize=10)
        fig.tight_layout(); save(fig, "figR6_nearest_neighbour")


# -----------------------------------------------------------------------------
# R7. Courbes d'apprentissage
# -----------------------------------------------------------------------------
if "learning" in ROBUST:
    print("\n[R7] Courbes d'apprentissage")
    R7_STORE = UnitStore("R7_learning_curves", {"models": ROB_MODELS, "seeds": ROB_SEEDS_SHORT, "fractions": ROB_FRACTIONS})
    for v in V:
        X, y, meta = DATA[v]; le, y_enc = enc(y); cols = list(X.columns)
        for s in ROB_SEEDS_SHORT:
            if all(R7_STORE.has(v, s, fr, m) for fr in ROB_FRACTIONS for m in ROB_MODELS): continue
            tr, va, te = three_way_split(y_enc, meta, s); fit_all = np.concatenate([tr, va])
            for fr in ROB_FRACTIONS:
                if fr < 1:
                    fi, _ = train_test_split(fit_all, train_size=fr, stratify=y_enc[fit_all], random_state=s)
                else:
                    fi = fit_all
                for model in ROB_MODELS:
                    if R7_STORE.has(v, s, fr, model): continue
                    rows = []
                    if len(np.unique(y_enc[fi])) == len(le.classes_):
                        pred = fit_predict(model, X, y_enc, fi, te, cols, s)
                        rows.append(dict(version=v, model=model, seed=s, fraction=fr, n_fit=len(fi),
                                         macro_f1=f1_score(y_enc[te], pred, average="macro")))
                    R7_STORE.add((v, s, fr, model), rows)
        print(f"   {v} done")
    R7_STORE.report()
    r7 = R7_STORE.frame()
    t7 = r7.groupby(["version", "model", "fraction"]).agg(n_fit=("n_fit", "mean"), macro_f1=("macro_f1", "mean"), std=("macro_f1", "std")).round(4)
    t7.to_csv(OUT / "tables" / "R7_learning_curves.csv"); show(t7)
    if HAS_MPL:
        fig, axes = plt.subplots(1, len(ROB_MODELS), figsize=(6 * len(ROB_MODELS), 4), squeeze=False, sharey=True)
        for ax, model in zip(axes[0], ROB_MODELS):
            for v in V:
                g = r7[(r7.version == v) & (r7.model == model)].groupby("fraction")
                n_ = g.n_fit.mean(); mu = g.macro_f1.mean(); sd = g.macro_f1.std()
                ax.plot(n_, mu, marker="o", color=PALETTE.get(v), label=v); ax.fill_between(n_, mu - sd, mu + sd, color=PALETTE.get(v), alpha=0.15)
            ax.set_xscale("log"); ax.set_xlabel("fitting rows (log scale)"); ax.set_ylabel("Macro-F1 (test)")
            ax.set_title(f"R7 · Learning curves — {model}", fontsize=10); ax.legend(frameon=False)
        fig.tight_layout(); save(fig, "figR7_learning_curves")


# -----------------------------------------------------------------------------
# R8. Figures complémentaires à partir de runs.csv
# -----------------------------------------------------------------------------
if "figures" in ROBUST and HAS_MPL and len(runs):
    print("\n[R8] Additional figures")
    # (a) rappel par famille : référence (F0, H0) et meilleure configuration de validation
    rr = runs.copy()
    rec = pd.DataFrame([json.loads(x) for x in rr.recall_per_class]).set_index(rr.index)
    rr = pd.concat([rr, rec.add_prefix("rec_")], axis=1)
    fam_cols = [f"rec_{f}" for f in FAMILIES if f"rec_{f}" in rr.columns]
    ref = rr[(rr.F == "F0_all") & (rr.H == "H0_default")].groupby(["version", "model"])[fam_cols].mean()
    ref.columns = [c[4:] for c in ref.columns]
    fig, ax = plt.subplots(figsize=(1.0 * len(ref.columns) + 2.5, 0.42 * len(ref) + 1.4))
    im = ax.imshow(ref.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(ref.shape[1]), ref.columns, rotation=35, ha="right"); ax.set_yticks(range(ref.shape[0]), [f"{a} · {b}" for a, b in ref.index])
    for i in range(ref.shape[0]):
        for j in range(ref.shape[1]):
            ax.text(j, i, f"{ref.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if ref.values[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="recall (test, mean over seeds)")
    ax.set_title("R8a · Recall per family, F0 + H0", fontsize=10); save(fig, "figR8a_recall_by_family")
    ref.round(4).to_csv(OUT / "tables" / "R8a_recall_by_family_F0H0.csv")
    # (b) validation contre test (sur-ajustement à la validation ?)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for v in RV:
        g = runs[runs.version == v]
        ax.scatter(g.val_macro_f1, g.macro_f1, s=8, alpha=0.5, color=PALETTE.get(v), label=v)
    lim = [runs[["val_macro_f1", "macro_f1"]].min().min() - 0.01, runs[["val_macro_f1", "macro_f1"]].max().max() + 0.01]
    ax.plot(lim, lim, ls="--", color="grey", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Validation Macro-F1"); ax.set_ylabel("Test Macro-F1"); ax.legend(frameon=False)
    gap_ = (runs.val_macro_f1 - runs.macro_f1)
    ax.set_title(f"R8b · Validation versus test (mean gap {100 * gap_.mean():+.2f} pts)", fontsize=10)
    save(fig, "figR8b_validation_vs_test")
    # (c) coût-performance
    fig, axes = plt.subplots(1, len(RV), figsize=(4.6 * len(RV), 3.8), squeeze=False, sharey=True)
    mk_ = dict(zip(MODELS, "osD^v"))
    for ax, v in zip(axes[0], RV):
        g = runs[runs.version == v].groupby(["model", "F", "H"])[["fit_s", "macro_f1"]].mean().reset_index()
        for m_, gg in g.groupby("model"):
            ax.scatter(gg.fit_s, gg.macro_f1, marker=mk_.get(m_, "o"), s=22, alpha=0.8, label=m_)
        gs_ = g.sort_values("fit_s"); front = gs_[gs_.macro_f1 >= gs_.macro_f1.cummax()]
        ax.step(front.fit_s, front.macro_f1, where="post", color="black", lw=0.8)
        ax.set_xscale("log"); ax.set_xlabel("fitting time (s, log)"); ax.set_title(f"{v}: cost versus Macro-F1", fontsize=9)
    axes[0, 0].set_ylabel("Macro-F1 (test)"); axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("R8c · Cost-performance Pareto front (F × H × model configurations)", fontsize=10)
    fig.tight_layout(); save(fig, "figR8c_cost_performance")
    # (d) variabilité entre graines : distribution par régime F (H0), par version et modèle
    fig, axes = plt.subplots(len(RV), 1, figsize=(10, 2.7 * len(RV)), squeeze=False, sharex=True)
    for ax, v in zip(axes[:, 0], RV):
        g = runs[(runs.version == v) & (runs.H == "H0_default")]
        pos, lab = 0, []
        for m_ in MODELS:
            for F in F_REGIMES:
                x = g[(g.model == m_) & (g.F == F)].macro_f1
                if len(x):
                    ax.boxplot(x, positions=[pos], widths=0.6, showfliers=False)
                    ax.scatter(np.full(len(x), pos), x, s=6, color="#4c72b0", alpha=0.7)
                lab.append(f"{m_}\n{F.split('_')[0]}"); pos += 1
            pos += 0.6
        ax.set_ylabel(f"{v}\nMacro-F1"); ax.set_xticks([])
    axes[-1, 0].set_xticks(np.concatenate([np.arange(len(F_REGIMES)) + i * (len(F_REGIMES) + 0.6) for i in range(len(MODELS))]),
                           lab, fontsize=6)
    fig.suptitle("R8d · Variability across seeds (H0), by model and feature regime", fontsize=10)
    fig.tight_layout(); save(fig, "figR8d_seed_variability")


# -----------------------------------------------------------------------------
# R9. Le poids de la version tient-il sans les colonnes soupçonnées ? (ajout du 19 décembre 2026)
# -----------------------------------------------------------------------------
# Plan réduit aux réglages par défaut (H0) : version × régime de features × modèle × graine. Même découpage et même
# pipeline que la boucle 8.1 ; le modèle final est ajusté sur train + validation et évalué une seule fois sur le test.
# « all features » reprend les exécutions H0 de runs.csv. « without suspects » refait, sans IAT, Number ni Weight, les
# exécutions des versions qui contiennent ces colonnes, et le régime aligné de toutes les versions sans la notion fondée sur IAT.
# Les parts de variance des deux plans se comparent terme à terme. Le réglage (H) n'y figure pas : il n'est pas refait.
_lows = {s.lower() for s in SUSPECT_FEATURES}
R9_SUS = {v: [c for c in DATA[v][0].columns if c.lower() in _lows] for v in V}              # colonnes soupçonnées présentes, par version
R9_NOTIONS = [n for n in common if any(ALIGNED[n][v] in R9_SUS[v] for v in V)]               # notions alignées fondées sur l'une d'elles
R9_COMMON = [n for n in common if n not in R9_NOTIONS]                                       # notions alignées restantes
if "iat" in ROBUST and len(runs) and not any(R9_SUS.values()):
    print("\n[R9] skipped: no suspected column (IAT, Number, Weight) in any version.")
if "iat" in ROBUST and len(runs) and any(R9_SUS.values()):
    print("\n[R9] Reduced factorial at default hyperparameters, with and without the suspected columns")
    R9_MODELS, R9_SEEDS, R9_F = list(MODELS), list(SEEDS), list(F_REGIMES)                   # mêmes modèles, graines et régimes que la boucle
    R9_SEL_FILE = RES / "selections_no_suspects.json"                                        # sélections F1-F3 refaites sans les colonnes soupçonnées
    R9_SEL = json.loads(R9_SEL_FILE.read_text()) if R9_SEL_FILE.exists() else {}
    print("   suspected columns: " + "; ".join(f"{v}: {R9_SUS[v] or 'none'}" for v in V) + f"; aligned notions removed: {R9_NOTIONS or 'none'}")

    def r9_needed(v, F):
        """True if removing the suspected columns changes the inputs of this version and regime."""
        return bool(R9_SUS[v]) or (F == "F4_aligned" and bool(R9_NOTIONS))

    def r9_columns(v, F, seed, Xn, y_enc, tr):
        """Input columns once the suspected ones are removed (same rules as prepare_columns)."""
        if F == "F4_aligned":
            return [ALIGNED[n][v] for n in R9_COMMON if ALIGNED[n][v] in Xn.columns], F
        if F in SEL_CACHED:
            key = f"{v}|{F}|{seed}|{TASK}|{SPLIT_MODE}|{IMBALANCE}|{K_FEATURES}|{len(tr)}|{Xn.shape[1]}|{SAMPLE_FP[v]}"
            if key not in R9_SEL:
                Xs, ys = Xn.iloc[tr], y_enc[tr]
                if len(Xs) > SEL_MAX_ROWS:
                    Xs, _, ys, _ = train_test_split(Xs, ys, train_size=SEL_MAX_ROWS, stratify=ys, random_state=seed)
                sel = Pipeline([("impute", SimpleImputer(strategy="median")), ("balance", make_sampler("rf", seed)),
                                ("select", make_selector(F, seed, Xn.shape[1]))]).fit(Xs, ys)
                R9_SEL[key] = list(np.array(Xn.columns)[sel.named_steps["select"].get_support()])
                R9_SEL_FILE.write_text(json.dumps(R9_SEL))
            return R9_SEL[key], "F0_all"
        return list(Xn.columns), F

    def r9_run(v, F, model, seed, without):
        """One default-hyperparameter run of loop 8.1: final model on train + validation, one evaluation on test."""
        X, y, meta = DATA[v]
        le, y_enc = enc(y)
        tr, va, te = three_way_split(y_enc, meta, seed)
        if without:
            Xn = X.drop(columns=R9_SUS[v])
            cols, Fp = r9_columns(v, F, seed, Xn, y_enc, tr)
        else:
            Xn = X
            cols, Fp = prepare_columns(F, v, X, y_enc, tr, seed)
        fit_idx = np.concatenate([tr, va]) if REFIT_ON_TRAIN_VAL else tr
        pipe = make_pipeline(model, Fp, {}, seed, len(cols)).fit(Xn.iloc[fit_idx][cols], y_enc[fit_idx])
        return float(f1_score(y_enc[te], pipe.predict(Xn.iloc[te][cols]), average="macro")), len(cols)

    h0 = runs[(runs.H == "H0_default") & runs.model.isin(R9_MODELS) & runs.seed.isin(R9_SEEDS) & runs.F.isin(R9_F)]
    # Contrôle : la fonction ci-dessus doit redonner un score de runs.csv quand rien n'est retiré
    _m0 = "rf" if "rf" in R9_MODELS else R9_MODELS[0]
    for v in V:
        ref_ = h0[(h0.version == v) & (h0.F == "F0_all") & (h0.model == _m0) & (h0.seed == R9_SEEDS[0])]["macro_f1"]
        if len(ref_):
            got_ = r9_run(v, "F0_all", _m0, R9_SEEDS[0], False)[0]
            print(f"   check {v} ({_m0}, F0, seed {R9_SEEDS[0]}): recomputed {got_:.6f}, runs.csv {float(ref_.iloc[0]):.6f}"
                  + ("" if abs(got_ - float(ref_.iloc[0])) < 1e-6 else "  <- WARNING: differs from the stored run (library versions or thread count changed?)"))

    R9_STORE = UnitStore("R9_no_suspects", {"models": R9_MODELS, "seeds": R9_SEEDS, "F": R9_F, "suspects": SUSPECT_FEATURES, "k": K_FEATURES,
                                            "aligned": R9_COMMON, "sel_rows": SEL_MAX_ROWS, "refit": REFIT_ON_TRAIN_VAL})
    t9 = time.time()
    for v in V:
        Fs = [F for F in R9_F if r9_needed(v, F)]
        if not Fs:
            continue
        for s in R9_SEEDS:
            for model in R9_MODELS:
                if R9_STORE.has(v, s, model): continue
                rows9 = []
                for F in Fs:
                    f1_, nf_ = r9_run(v, F, model, s, True)
                    rows9.append(dict(version=v, F=F, model=model, seed=s, n_features=nf_, macro_f1=f1_))
                R9_STORE.add((v, s, model), rows9)
            print(f"   {v} seed {s} done ({time.time() - t9:.0f}s)")
    R9_STORE.report()
    new9 = R9_STORE.frame()
    cols9 = ["version", "F", "model", "seed", "n_features", "macro_f1"]
    base9 = h0[cols9].copy()
    same9 = base9[[not r9_needed(v, F) for v, F in zip(base9.version, base9.F)]]             # exécutions inchangées par le retrait (reprises de runs.csv)
    r9 = pd.concat([base9.assign(features="all features"),
                    pd.concat([new9[cols9], same9], ignore_index=True).assign(features="without suspects")], ignore_index=True)
    r9["seed"] = r9["seed"].astype(int)
    r9.to_csv(OUT / "tables" / "R9_reduced_factorial_runs.csv", index=False)
    n9 = r9.groupby("features").size()
    print(f"   runs: {n9.to_dict()} (expected {len(V) * len(R9_F) * len(R9_MODELS) * len(R9_SEEDS)} in each design)")

    # (a) scores de référence (F0, H0), par version et modèle, et écarts entre versions
    ref9 = r9[r9.F == "F0_all"].groupby(["features", "model", "version"])["macro_f1"].agg(["mean", "std"]).round(4)
    ref9.to_csv(OUT / "tables" / "R9b_reference_scores_with_vs_without_suspects.csv"); show(ref9["mean"].unstack("version"))
    gap9 = []
    for feat in ("all features", "without suspects"):
        for model in R9_MODELS:
            g_ = r9[(r9.features == feat) & (r9.F == "F0_all") & (r9.model == model)]
            for a, b in PAIRS:
                xa, xb = g_[g_.version == a].macro_f1, g_[g_.version == b].macro_f1
                if len(xa) and len(xb):
                    lo_, hi_ = boot_diff_ci(xa, xb)
                    gap9.append(dict(features=feat, model=model, pair=f"{a}-{b}", gap_pts=100 * (xa.mean() - xb.mean()), CI_low=100 * lo_, CI_high=100 * hi_))
    gap9 = pd.DataFrame(gap9); gap9.round(3).to_csv(OUT / "tables" / "R9d_version_gaps_with_vs_without_suspects.csv", index=False)
    if len(gap9): show(gap9.pivot_table(index=["model", "pair"], columns="features", values="gap_pts").round(2))

    # (b) parts de la variance totale dans le plan réduit, avec et sans les colonnes soupçonnées ; IC par bootstrap des graines
    form9 = "macro_f1 ~ (C(V) + C(F) + C(M)) ** 2"

    def shares9(data):
        a_ = anova_lm(smf.ols(form9, data=data).fit(), typ=2)
        return a_["sum_sq"] / float(((data["macro_f1"] - data["macro_f1"].mean()) ** 2).sum())

    B9 = 60 if DEMO else 400
    _fp9 = hashlib.sha1(pd.util.hash_pandas_object(r9[["version", "F", "model", "seed", "features"]].astype(str).assign(f1=r9["macro_f1"].round(10)),
                                                   index=False).values.tobytes()).hexdigest()[:10]
    _b9file = OUT / "cache" / "units" / f"R9_bootstrap_{_fp9}_{B9}.csv"
    if _b9file.exists() and not recompute("R9_no_suspects"):
        sh9 = pd.read_csv(_b9file); print(f"  [cache R9] bootstrap reused -> {_b9file.name}")
    else:
        rng9 = np.random.default_rng(GLOBAL_SEED); sh_rows = []
        for feat in ("all features", "without suspects"):
            d9 = r9[r9.features == feat].rename(columns={"version": "V", "model": "M"})
            base_ = shares9(d9)
            seeds_by_v = {v: sorted(d9[d9.V == v].seed.unique()) for v in d9.V.unique()}
            boots9 = []
            for b in range(B9):
                parts9 = []
                for v, ss in seeds_by_v.items():
                    for j, s in enumerate(rng9.choice(ss, size=len(ss), replace=True)):
                        parts9.append(d9[(d9.V == v) & (d9.seed == s)].assign(seed=j))
                boots9.append(shares9(pd.concat(parts9, ignore_index=True)))
            boots9 = pd.DataFrame(boots9)
            for term in base_.index:
                sh_rows.append(dict(features=feat, term=term, share=float(base_[term]),
                                    CI_low=float(boots9[term].quantile(0.025)), CI_high=float(boots9[term].quantile(0.975))))
        sh9 = pd.DataFrame(sh_rows); _b9file.parent.mkdir(parents=True, exist_ok=True); sh9.to_csv(_b9file, index=False)
    sh9w = sh9.pivot(index="term", columns="features", values=["share", "CI_low", "CI_high"])
    sh9w = sh9w.reindex(sh9[sh9.features == "all features"].sort_values("share", ascending=False)["term"])
    sh9t = pd.DataFrame({f"{val}_pct_{feat.replace(' ', '_')}": 100 * sh9w[(val, feat)]              # tableau à plat, en % : une ligne par terme
                         for feat in ("all features", "without suspects") for val in ("share", "CI_low", "CI_high")})
    sh9t.insert(0, "term_label", [nom_terme(t_) for t_ in sh9t.index])
    sh9t.round(3).to_csv(OUT / "tables" / "R9c_variance_shares_with_vs_without_suspects.csv")
    print("Shares of total variance in the reduced design (default hyperparameters), in %:"); show((100 * sh9w["share"]).round(2))
    print("Reading: if the version share stays first without the suspected columns, the weight of the version does not rest on the leak alone. "
          "These shares are not those of T6c: the tuning factor is absent from this reduced design.")
    if HAS_MPL:
        terms9 = list(sh9w.index); yy = np.arange(len(terms9))
        fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(terms9) + 1.4))
        for off_, feat, col_ in ((-0.19, "all features", "#4c72b0"), (0.19, "without suspects", "#c44e52")):
            g_ = sh9[sh9.features == feat].set_index("term").reindex(terms9)
            ax.barh(yy + off_, 100 * g_["share"], height=0.36, color=col_, label=feat if feat == "all features" else "without " + ", ".join(SUSPECT_FEATURES),
                    xerr=[100 * (g_["share"] - g_["CI_low"]).clip(lower=0), 100 * (g_["CI_high"] - g_["share"]).clip(lower=0)], capsize=2)
        ax.set_yticks(yy, [nom_terme(t_) for t_ in terms9]); ax.invert_yaxis()
        ax.set_xlabel("Share of total Macro-F1 variance (%), default hyperparameters; bars: 95% CI (seed bootstrap)")
        ax.set_title("R9 · Variance shares with and without IAT/Number/Weight", fontsize=10); ax.legend(frameon=False, fontsize=8)
        save(fig, "figR9_variance_shares_without_suspects")


# -----------------------------------------------------------------------------
# Synthèse des analyses de robustesse (ajoutée au brouillon de conclusion)
# -----------------------------------------------------------------------------
rob_lines = ["", "### Robustness analyses (section 16)", ""]
try:
    if "split" in ROBUST and "r1" in dir() and len(r1):
        _p1 = r1.pivot_table(index=["version", "model", "seed"], columns="split", values="macro_f1")
        for (v, m), g in (_p1["random"] - _p1["capture"]).groupby(level=["version", "model"]):
            lo, hi = boot_mean_ci(g)
            rob_lines.append(f"- R1 {v}/{m}: the random split inflates Macro-F1 by {100 * g.mean():+.2f} pts "
                             f"(95% CI {100 * lo:+.2f} to {100 * hi:+.2f}) compared with the capture-level split.")
    if "composition" in ROBUST and "gaps2" in dir() and len(gaps2):
        for _, r in gaps2.iterrows():
            rob_lines.append(f"- R2 {r.model} {r.pair}: gap {100 * r.gap_uncontrolled:+.2f} pts uncontrolled, "
                             f"{100 * r.gap_controlled:+.2f} pts with controlled composition (95% CI {100 * r.CI_low:+.2f} to {100 * r.CI_high:+.2f}).")
    if "stats" in ROBUST and "sh" in dir():
        for t_ in ("C(V)", "C(M)", "C(F)", "C(H)"):
            if t_ in sh.index:
                rob_lines.append(f"- R3 variance share {nom_terme(t_)}: {100 * sh.loc[t_, 'macro_f1']:.2f} % "
                                 f"(95% CI {100 * sh.loc[t_, 'CI_low']:.2f}–{100 * sh.loc[t_, 'CI_high']:.2f}; logit {100 * sh.loc[t_, 'logit_f1']:.2f} %; ranks {100 * sh.loc[t_, 'rank_f1']:.2f} %).")
        if "tost" in dir() and len(tost):
            rob_lines.append(f"- R3 tuning equivalence within ±1 point (TOST, Holm): {int(tost['equivalent_±1pt'].sum())}/{len(tost)} version × F × H comparisons.")
    if "leakage" in ROBUST and "r6" in dir() and len(r6):
        for _, r in r6.iterrows():
            rob_lines.append(f"- R6 {r.version} ({r.split}): 1-NN Macro-F1 {r.macro_f1_1NN:.3f}, near-duplicates {100 * r.near_duplicate_share:.1f} %.")
    for v_, r_ in (IAT_AUDIT.items() if "IAT_AUDIT" in dir() else []):
        _p = ([f"{r_['complete_inside_pct']:.2f} % of dated rows fall within a capture period of the same attack for the {r_['n_complete']} attack(s) "
               f"whose captures are all in {r_['reference']} ({r_['complete_other_pct']:.2f} % within a period of another attack)"] if r_["n_complete"] else [])
        _p += ([f"{r_['partial_inside_pct']:.2f} % for the {r_['n_partial']} attack(s) with only part of their captures in {r_['reference']}"] if r_["n_partial"] else [])
        rob_lines.append(f"- 4.4 {v_}: IAT × k is a date for {r_['dated_pct']:.2f} % of {r_['rows']:,} rows (k = "
                         + ", ".join(f"{k} for {sh_:.2f} %" for k, sh_ in r_["factors"].items())
                         + f"). With the {r_['reference']} timestamps read as {r_['zone']}: " + "; ".join(_p) + ".")
    if "transf_ns" in dir() and len(transf_ns):
        _o = cmp_ns[cmp_ns.index.get_level_values("train") != cmp_ns.index.get_level_values("test")]
        rob_lines.append(f"- 13.1b transfer between different versions: mean Macro-F1 {_o[_with].mean():.3f} with all aligned notions, "
                         f"{_o[_without].mean():.3f} without {'/'.join(SUS_NOTIONS)}.")
    if "iat" in ROBUST and "sh9" in dir() and len(sh9):
        for feat_ in ("all features", "without suspects"):
            g9_ = sh9[sh9.features == feat_].set_index("term")
            rob_lines.append(f"- R9 reduced design, default hyperparameters ({feat_}): "
                             + "; ".join(f"{nom_terme(t_)} {100 * g9_.loc[t_, 'share']:.2f} % (95% CI {100 * g9_.loc[t_, 'CI_low']:.2f}–{100 * g9_.loc[t_, 'CI_high']:.2f})"
                                         for t_ in ("C(V)", "C(M)", "C(F)") if t_ in g9_.index) + ".")
except Exception as e:
    rob_lines.append(f"- (incomplete summary: {e})")
rob_text = "\n".join(rob_lines)
print(rob_text)
with open(OUT / "conclusion_draft.md", "a", encoding="utf-8") as fh:
    fh.write("\n" + rob_text + "\n")

print("\nFinal list of figures:")
for p in sorted((OUT / "figures").glob("*.png")):
    print("  ", p.name)
