# Kaggle submissions log

This table is written by `src/submissions.py`: do not edit it by hand.

**How to submit** (at the end of your notebook, after fitting the final model):

```python
from src.submissions import submit, publish, record_kaggle_score

submission = pd.DataFrame({"ID": test.index, "repeat_purchase_90d": test_pred})  # 0/1 labels, threshold applied
version = submit(submission, notebook="my_notebook", model="short model description",
                 cv_f1=honest_cv_f1, notes="threshold, features, anything worth knowing")
publish(version)                        # commit + push: the version number is now taken
```

Then upload `submissions/ML_Group_41_VersionXX.csv` on Kaggle and record the public score:

```python
record_kaggle_score(version, 0.77033)
publish(version)
```

- **Version numbers, date and author are automatic.** Re-running a notebook with the same predictions reuses its version.
- `submit` stops if GitHub has commits you have not pulled: run `git pull`, then run the cell again.
- `cv_f1` is the honest validation estimate (time CV + 90-day gap). Kaggle should land close to it.

| Version | Date | Author | Notebook / model | CV F1 | Kaggle public F1 | Notes |
|---|---|---|---|---|---|---|
| 01 | 2026-10-11 | Ludovico Piras | submission_baseline_ludovico · logistic regression (median impute + scaling + one-hot) | 0.771 | 0.77033 | threshold 0.34 from time CV + gap; CV ROC AUC 0.778; 80% predicted 1; no feature work |
| 02 | 2026-10-15 | Ludovico Piras | submission_v02_ludovico · logistic regression + linear recipe (median/mode, log1p, robust scaler, one-hot min 50) | 0.781 | 0.77511 | threshold 0.38 from time CV + gap; CV ROC AUC 0.783; 77% predicted 1; same model as V01, only preprocessing changed |
| 03 | 2026-10-15 | Ludovico Piras | submission_v03_v04_ludovico · logistic regression + linear recipe + month + L1 selection (C=0.05) | 0.802 | 0.80397 | threshold 0.43 from time CV + gap; CV ROC AUC 0.796; 74% predicted 1 |
| 04 | 2026-10-15 | Ludovico Piras | submission_v03_v04_ludovico · gradient boosting (default) + tree recipe + month, no selection | 0.777 | 0.79611 | threshold 0.35 from time CV + gap; CV ROC AUC 0.774; 78% predicted 1 |
| 05 | 2026-10-20 | Ludovico Piras | tuning_ludovico · EXPLORATORY blend (soft vote) of tuned logistic (C=0.03, select=L1 C=0.02) + tuned boosting (min_samples_leaf=200, max_leaf_nodes=31, max_iter=100, max_features=0.5, learning_rate=0.05, l2_regularization=10.0) | 0.803 | 0.80193 | not the final model (did not pass the 2-SEM rule vs V03); threshold 0.39; CV ROC AUC 0.804; 78% predicted 1 |
| 06 | 2026-10-22 | Bosch | submission_v06_v07_nico · logistic regression + linear recipe + month + seasonal + L1 selection (C=0.05) | 0.789 | 0.78703 | V03 + seasonal (purchases in the 90 days after the same date 1-3 years earlier); threshold 0.35 from time CV + gap; CV ROC AUC 0.801; rolling honest F1 +0.0075 vs V03 features (features_nico §5); 84% predicted 1 |
| 07 | 2026-10-22 | Bosch | submission_v06_v07_nico · V06 model (logistic + month + seasonal + L1 C=0.05) with V03's threshold | 0.796 | 0.79512 | threshold 0.43 fixed to V03's (own CV rule gives 0.35; OOF F1 curve flat 0.34-0.46); isolates the seasonal features: compare with V03 (same threshold) and V06 (same model); CV F1 = fold 3 at this threshold; 74% predicted 1 |
| 08 | 2026-10-24 | Bosch | submission_v08_nico · logistic regression + linear recipe + month x region (RG17/other) + L1 selection (C=0.05) | 0.798 | 0.80487 | EXPLORATORY (did not pass the 2-SEM rule): V03 with the month split by commercial region; threshold 0.43 from time CV + gap; CV ROC AUC 0.802; 8 half-year folds +0.0055 ROC AUC vs V03 (7/8); 76% predicted 1 |
| 09 | 2026-10-27 | Ludovico Piras | features_cycle_ludovico · blend · LR month x region + region / GB month + region + next peak + seasonal (L1 C=0.05; tuned boosting of tuning_ludovico) | 0.810 | 0.80387 | threshold 0.42 from time CV + gap; CV ROC AUC 0.814; rolling F1 8 folds 0.767 (V03 0.748); 76% predicted 1 |
| 10 | 2026-11-27 | Bosch | notebook_submission_v10 · logistic regression (saga, L1, C=1, balanced) + V10 recipe (median/mode, log1p skewed, min-max, rare levels grouped) + month x region + selection filter -> RFE -> L1 | 0.756 | 0.81012 | new group protocol: 8 half-year folds + 90-day gap; ROC AUC 0.8046, rolling F1 0.7563 (CV F1 column); threshold 0.42 from all 8 folds; 72% predicted 1; scores from compare_versions_ludovico |
| 11 | 2026-12-03 | Bosch | notebook_submission_v11 · soft vote (equal weights) of V10 logistic + RandomForest + HistGB, on the V10 pipeline (exp_02_models / exp_03_ensembles) | 0.762 | 0.80195 | 8 half-year folds: ROC AUC 0.8123 (+0.0077 vs V10, beyond 2 SEM), rolling F1 0.7620 (CV F1 column); threshold 0.43 from all 8 folds; 75% predicted 1; scores from compare_versions_ludovico |
| 12 | 2026-12-03 | Ludovico Piras | submission_v12_v14_ludovico · V10 pipeline (recipe, month x region, filter -> RFE -> L1 selection) + soft vote of V09's models: logistic (default) + HistGB (V09 settings) | 0.756 | 0.80500 | 8 half-year folds: ROC AUC 0.8055, rolling F1 0.7558 (CV F1 column); threshold 0.45 from all 8 folds; 74% predicted 1 |
| 13 | 2026-12-03 | Ludovico Piras | submission_v12_v14_ludovico · soft vote of nested-tuned families (search_ludovico): logistic + KNN + MLP + HistGB + AdaBoost | 0.759 | 0.79807 | 8 half-year folds: ROC AUC 0.8132, rolling F1 0.7591 (CV F1 column); threshold 0.42 from all 8 folds; 77% predicted 1 |
| 14 | 2026-12-03 | Ludovico Piras | submission_v12_v14_ludovico · soft vote: V10 + KNN + MLP + HistGB + AdaBoost (V13 with V10 in place of our logistic) | 0.761 | 0.80190 | 8 half-year folds: ROC AUC 0.8142, rolling F1 0.7611 (CV F1 column); threshold 0.40 from all 8 folds; 79% predicted 1 |
| 15 | 2026-12-04 | Ludovico Piras | submission_v15_v16_ludovico · V10 pipeline (recipe, month x region, filter -> RFE -> L1) + soft vote of logistic (C=5.23) + KNN + MLP + HistGB + AdaBoost (search_ludovico settings); V13 on Nico's preprocessing | 0.756 | 0.80100 | 8 half-year folds: ROC AUC 0.8069, rolling F1 0.7560 (CV F1 column); threshold 0.46 from all 8 folds; 73% predicted 1 |
| 16 | 2026-12-04 | Ludovico Piras | submission_v15_v16_ludovico · V10 pipeline + soft vote of V10 logistic + KNN + MLP + HistGB + AdaBoost (search_ludovico settings); V14 on Nico's preprocessing | 0.754 | 0.80100 | 8 half-year folds: ROC AUC 0.8071, rolling F1 0.7536 (CV F1 column); threshold 0.45 from all 8 folds; 73% predicted 1 |
| 17 | 2026-12-05 | Ludovico Piras | submission_v17_ludovico · official pipeline (V10 recipe + month x region, region, next peak, seasonal; V10 selection for the logistic only) + time-ordered blend of logistic (C=1.05, balanced) + extra trees + GB, logistic final learner on the last half-year (official_ensembles_ludovico) | 0.763 | 0.79611 | folds 2-8: ROC AUC 0.8159 (best of 60 combiners, optimistic; nested selection 0.8094), rolling F1 0.7633 (folds 3-8); threshold 0.42; 76% predicted 1 |
| 18 | 2026-12-06 | Ludovico Piras | submission_v18_ludovico · official pipeline (as V17) + soft vote, equal weights, of logistic (C=1.05, balanced) + extra trees + GB, each fitted on every training row (V17's members without the final learner) | 0.764 | 0.80676 | 8 half-year folds: ROC AUC 0.8140 (members nested, the three picked by the combiner search; nested choice of a vote 0.8131), rolling F1 0.7642; vs V10 beyond 2 SEM on both; threshold 0.42; 76% predicted 1 |
| 19 | 2026-12-06 | Ludovico Piras | submission_v19_ludovico · official pipeline (as V17) + soft vote, equal weights, of logistic (C=1.05, balanced) + extra trees + GB, each fitted on every training row (V17's members without the final learner) | 0.764 | 0.80871 | V18 with the log1p columns of the search (fixes V18); 8 half-year folds: ROC AUC 0.8140 (members nested, the three picked by the combiner search; nested choice of a vote 0.8131), rolling F1 0.7642; vs V10 beyond 2 SEM on both; threshold 0.42; 76% predicted 1 |
