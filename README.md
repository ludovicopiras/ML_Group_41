# Predicting 90-Day Repeat Purchases

Machine Learning 2026/27 · NOVA IMS · Group 41 · Ludovico Piras, Nicolò Boscherini, Mattia Vannutelli

Repository: https://github.com/ludovicopiras/repeat-purchase-prediction (course name: ML_Group_41)

**My contribution:** I led the modelling pipeline: the shared code in `src/` (cleaning, time-fold validation, features, final model, adversarial validation), the model search and ensembles, the threshold choice and the open-ended drift analysis.

After each purchase, will the customer buy again within 90 days (`repeat_purchase_90d`)? A binary classification for
the wholesaler *Everything & Then Some, Ltd.*, scored with F1 in a Kaggle competition.
Data: [RicardoSantos0/ML_DSAA_Practicals](https://github.com/RicardoSantos0/ML_DSAA_Practicals) (`project/data/`).

**The delivery is [`notebooks/ML_Group_41_final.ipynb`](notebooks/ML_Group_41_final.ipynb).**

## Result

The final model (**V19**) is an equal soft vote of logistic regression, extra trees and gradient boosting, labelled at
threshold 0.42. Every choice was made on eight half-year time folds with a 90-day gap, comparing candidates on ROC AUC
with a paired two-standard-error rule.

| Version | Model | Nested ROC AUC | Rolling F1 | Kaggle public F1 |
|---|---|---|---|---|
| **V19 (final)** | soft vote: logistic + extra trees + gradient boosting | 0.814 | 0.764 | 0.809 |
| V10 (reference) | logistic regression (L1) + feature selection | 0.804 | 0.756 | 0.810 |
| always predict 1 | | 0.5 | 0.710 | |

The open-ended section asks whether the test set is distributed like the training set. It is not (adversarial
ROC AUC 0.99), mostly because customer histories grow with time; the columns the model needs drift little, and a
model frozen for years ranks customers as well as a retrained one.

## Structure

```
notebooks/
  ML_Group_41_final.ipynb   the delivery: business needs, exploration, preprocessing, models, open-ended, deployment
  experiments/              working notebooks behind each decision, with their own README (index and reading order)
  homework/                 the course homework (separate delivery)
src/                        code imported by the notebooks
  cleaning.py               fixed cleaning rules (impossible values, exact identities)
  validation.py             time folds, paired two-SEM comparison, threshold, rolling F1
  preprocessing.py          preprocessing recipe and feature selection sequence
  features.py               calendar and cycle features (month x region, region, next peak, seasonality)
  models.py                 the final model (V19) and the reference (V10)
  open_ended.py             adversarial validation and permutation importance (section IV)
  course_search.py          cached random search, from the course practicals
  submissions.py            writes and logs the Kaggle submission files
  paths.py                  project paths
results/                    saved results of the long model search, read by the final notebook
data/raw/                   competition data (train, test, clientes, sample submission)
submissions/                every file sent to Kaggle (final: ML_Group_41_Version19.csv)
docs/                       project brief, Kaggle submissions log (submissions.md)
environment.yml             conda environment
```

## How to run

```bash
conda env create -f environment.yml
conda activate machine_learning
jupyter notebook notebooks/ML_Group_41_final.ipynb
```

To run the notebook, keep the whole repository: it imports `src/` and reads `results/` and `data/raw/`.
The final notebook runs end to end in about 5 minutes. The model search (about 90 minutes,
`notebooks/experiments/official_search_ludovico.ipynb`) is not re-run: its code is in the notebook, commented, and its
results are read from `results/`. The deployment section rebuilds `submissions/ML_Group_41_Version19.csv` and checks
it against the file sent to Kaggle.

The experiment notebooks are kept as a record. Some of them load intermediate files from `data/processed/`, which is
not versioned, so they cannot all be re-run from a fresh clone without repeating the long searches.
