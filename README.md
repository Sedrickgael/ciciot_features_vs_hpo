# Same Traffic, Different Truths

Code and result tables of the study "Same Traffic, Different Truths: Dataset Version Effects Outweigh Feature Selection and Hyperparameter Tuning in IoT Intrusion Detection".

The study compares three published versions of the same captures from the Canadian Institute for Cybersecurity: CICIoT2023 with 46 features (A1), CICIoT2023 in per-capture CSV files with 39 features (A2) and CIC IoT-DIAD 2024 (B).

## Content

| File | Content |
|---|---|
| `ciciot_features_vs_hpo_robust_iat.py` | Whole pipeline: sampling, quality audit, 900-run factorial design, statistics, transfer, ablation, robustness analyses, and the reading of the IAT column of A1 as a capture date |
| `runs.csv` | The 900 runs of the main design, one row per run |
| `tables/` | Result tables written by the script |
| `anova_sans_regression_logistique.py` | Variance shares with and without logistic regression, computed from `runs.csv` |
| `make_figures_en.py` | Figures of the English article, drawn from the existing results without any training |
| `figure_data/` | Values plotted in figures 2, 8, S2, S10 and S13 that are not in the tables |
| `figures/` | Figures 2, 4 to 10 and S1 to S19, in PNG (600 dpi) and PDF |
| `diagrams/` | Figures 1 and 3, as draw.io files in English and French, with their PNG exports |
| `article/` | French version of the article and its supplementary tables S1 to S11, in Word and PDF |
| `environment.yml` | Conda environment, with pinned versions |

## Data

The datasets are not included. Download them from the Canadian Institute for Cybersecurity and place the CSV files in these folders:

| Folder | Files |
|---|---|
| `data/raw/CICIoT2023/V2023/` | CICIoT2023, 46-feature version (the study read 20 `part-*` files) |
| `data/raw/CICIoT2023/CSV/` | CICIoT2023, one CSV file per capture |
| `data/raw/CIC-IoT-DIAD-2024/` | CIC IoT-DIAD 2024, flow CSV files |

## Usage

```bash
conda env create -f environment.yml
conda activate ciciot-fh

# whole pipeline on synthetic data
python ciciot_features_vs_hpo_robust_iat.py --demo

# real data, all analyses
python ciciot_features_vs_hpo_robust_iat.py --robust all,hpo

# variance shares with and without logistic regression
python anova_sans_regression_logistique.py runs.csv
```

The main design took about 200 hours of computation on a MacBook Pro (M5 Pro). Finished units are cached in `outputs/`, so an interrupted run resumes where it stopped.

## Figures

```bash
python make_figures_en.py                # all the figures, in less than a minute
python make_figures_en.py --only 9,S7    # only some of them
```

This script does not rerun the experiments. It needs neither the datasets nor the cache: it reads `tables/`, `runs.csv` and `figure_data/`, which hold the results of the pipeline, and only draws. The figures are written to `figures/` at their printed size (13.9 cm wide at most).

The pipeline draws five figures from values that it does not write to a table. They are stored in `figure_data/`:

| File | Figure | Content |
|---|---|---|
| `figure2_iat_points.csv` | 2 | At most 400 sampled IAT values per attack, with the vertical offset that spreads the points |
| `figure8_split_scores_by_seed.csv` | 8 | Macro-F1 and per-family recall of each seed, for the random split and the split by capture |
| `figureS2_pca_cumulative_variance.csv` | S2 | Cumulative variance of the principal components |
| `figureS10_spearman_aligned_notions.csv` | S10 | Spearman correlations between the 14 aligned notions |
| `figureS13_nearest_distances.csv` | S13 | Distance from 6000 test rows to their nearest fitting row |
