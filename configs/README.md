# Training configuration

Edit [configs/t1.yaml](t1.yaml), [configs/t2.yaml](t2.yaml), or [configs/t4.yaml](t4.yaml) to change the settings for that task.
The T1 file has separate `baseline` and `extended` sections. Under `models`, each `grid` lists the values to try for an estimator, and `fixed` applies the same settings to every candidate.
Both [pinned training environments](../README.md#python-environments) include PyYAML. Existing CLI options such as `--fingerprint`, `--loss`, and `--epochs` override the corresponding defaults where supported.
