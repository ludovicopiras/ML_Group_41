# Experiments

The working notebooks behind `notebooks/ML_Group_41_final.ipynb`, kept as the record of how each decision was taken.
The final notebook is self-contained: it does not need any of them to run.

**Reading order.** The project went through two pipelines. The first (V01–V09) was built step by step in the
numbered notebooks (EDA → cleaning → validation → preprocessing → features → models). V10 rebuilt everything in one
end-to-end notebook, and the **official pipeline** (V17–V19, in `src/`) starts from it. Notebooks marked
**→ final** produced a result the final notebook uses.

**Running them.** Several notebooks `%run` an earlier one (for example `preprocessing_ludovico` runs validation and
cleaning first), so keep them in this folder. The long searches save their results in `data/processed/`, which is not
versioned: notebooks that load those files cannot be re-run from a fresh clone without re-running the searches
(hours). The parts the final notebook needs were exported to `results/`.

XGBoost and LightGBM appear in `search_ludovico`, `official_search_ludovico` and `ensembles_ludovico` as a comparison
only: they are not among the packages allowed by the brief, their code is commented out, and no submitted model uses
them.

## 1. Exploration, cleaning, validation

| Notebook | What it decides |
|---|---|
| `eda_ludovico` | data quality, target, time structure, repeated customers, relations with the target |
| `eda_mattia` | exploratory analysis (structure, quality, target balance, time) |
| `cleaning_ludovico` | fixed cleaning rules: impossible values → missing, rebuilt from exact identities (`src/cleaning.py`) |
| `validation_ludovico` | the validation scheme: time folds with a 90-day gap, chosen because it copies the real train → test split |

## 2. Preprocessing and features (first pipeline)

| Notebook | What it decides |
|---|---|
| `preprocessing_ludovico` | missing values, skew, scaling, outliers, encoding, each by a paired comparison |
| `preprocessing_nico` | the same questions with a second recipe (the one V10 adopts) |
| `preprocessing_hybrid_nico` | hybrids of the two recipes: none beats V03 |
| `features_ludovico` | feature engineering and selection: only the month of purchase helps |
| `features_nico` | the customer's purchase history and seasonality |
| `features_region_nico` | the 4-month cycle belongs to commercial region RG17 → month × region |
| `features_cycle_ludovico` | cycle features from `clientes.csv` (region, days to the next peak), V09 |

## 3. Models and tuning (first pipeline)

| Notebook | What it decides |
|---|---|
| `models_ludovico` | five algorithms × two recipes: which models go on to tuning |
| `tuning_ludovico` | tuning of logistic regression, KNN and gradient boosting, V05 |
| `search_ludovico` | random search with nested CV over the model families |
| `ensembles_ludovico` | voting, stacking and blending of the tuned families (V13, V14) |
| `preprocessing_2x2_ludovico` | preprocessing or features: which one explains the gap between V09 and V10 |

## 4. Official pipeline (V17–V19)

| Notebook | What it decides |
|---|---|
| `official_features_ludovico` | features and selection per model family, with a linear and a tree model |
| `official_search_ludovico` | **→ final** random search with nested CV over seven scikit-learn families (about 90 minutes) |
| `official_ensembles_ludovico` | **→ final** voting, stacking and blending in time order: the blend of V17 |
| `official_threshold_ludovico` | rules for setting the threshold, each scored with rolling F1 |
| `compare_versions_ludovico` | **→ final** every submitted version on the same eight folds; the vote of V19 and its threshold (0.42) |
| `nested_versions_ludovico` | **→ final** nested ROC AUC of the submitted versions (V10's nested score) |
| `open_ended_drift_ludovico` | standalone version of section IV (train / test drift); saves its figures in `figures/` |

## 5. Submissions

One notebook per Kaggle submission (or pair of submissions). Each one writes `submissions/ML_Group_41_VersionXX.csv`
and logs it in `docs/submissions.md`, with the model, the validation score and the Kaggle public score.

| Notebook | Versions | Kaggle public F1 |
|---|---|---|
| `submission_baseline_ludovico` | V01, logistic regression baseline | 0.770 |
| `submission_v02_ludovico` | V02, + preprocessing | 0.775 |
| `submission_v03_v04_ludovico` | V03 logistic + month + L1, V04 gradient boosting | 0.804, 0.796 |
| `submission_v06_v07_nico` | V06 / V07, + seasonality | 0.787, 0.795 |
| `submission_v08_nico` | V08, month × region | 0.805 |
| `notebook_submission_v10` | **V10**, end-to-end pipeline, the reference model (`src/models.v10_model`) | 0.810 |
| `notebook_submission_v11` | V11, soft vote of V10 + random forest + HistGB | 0.802 |
| `submission_v12_v14_ludovico` | V12–V14, votes built from V09 and V10 | 0.805, 0.798, 0.802 |
| `submission_v15_v16_ludovico` | V15 / V16, V13 and V14 on V10's preprocessing | 0.801, 0.801 |
| `submission_v17_ludovico` | V17, the blend of `official_ensembles_ludovico` | 0.796 |
| `submission_v18_ludovico` | V18, soft vote of V17's members (superseded by V19) | 0.807 |
| `submission_v19_ludovico` | **V19, the final model** (`src/models.final_model`) | 0.809 |

V05 comes from `tuning_ludovico` (0.802) and V09 from `features_cycle_ludovico` (0.804).
