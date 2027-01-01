# Training configuration

Edit [configs/t1.yaml](t1.yaml), [configs/t2.yaml](t2.yaml), or [configs/t4.yaml](t4.yaml) to change the settings for that task.
The T1 file has separate `baseline` and `extended` sections. Under `models`, each `grid` lists the values to try for an estimator, and `fixed` applies the same settings to every candidate.
Both [pinned training environments](../README.md#python-environments) include PyYAML. Existing CLI options such as `--fingerprint`, `--loss`, and `--epochs` override the corresponding defaults where supported.

For T2, `--benchmark` runs all four representations and both neural losses. Use `--fingerprint all --loss mse` or `--fingerprint all --loss ordinal` to run a single loss across all four. `--loss both` shares raw features and fitted classical models between the two neural variants.

T2 KNN uses Jaccard distance for Morgan, Euclidean distance on standardized RDKit descriptors, and cosine distance for CheMeleon and OpenPOM. Raw features are reused from `.cache/t2_features/` when their inputs match. RDKit imputation and scaling are fitted on each training fold.

T2 saves per-descriptor RMSE, MAE, and Spearman values in `per_descriptor_metrics.csv` and reports across-fold values in `per_descriptor_summary.csv`. Fold-level `spearman_defined` counts descriptors with a defined correlation. OpenPOM runs save `pretraining_overlap.csv` and accept `--openpom-training-csv` for a custom checkpoint's reference data.
