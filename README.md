# PERFORMANCE EVALUATION OF TRADITIONAL AND MACHINE LEARNING-BASED IMPUTATION METHODS ON LONGITUDINAL DATA

## Dataset

`EP16dat4` is a subset of a primary biliary cholangitis (PBC) clinical trial dataset. It contains 1,945 visits from 312 patients and 10 original variables. The five imputation targets are `ascites` and `copper` at the patient level, and `hepato`, `bili`, and `albumin` at the visit level. There are 876 naturally missing values across `ascites`, `copper`, and `hepato`.

- [Raw dataset](archived_benchmark/input/EP16dat4.csv) and its [SHA-256 checksum](archived_benchmark/input/EP16dat4.sha256).
- [Cleaned dataset and patient-level train, validation, and test splits](archived_benchmark/results/preprocessing).

## Research topic

This study examines how missing data affects longitudinal clinical analysis. It measures how many observations listwise and pairwise deletion retain on the naturally incomplete data. It also compares how well Mean, Median, Mode, KNN, MICE, and RF-FCS recover masked values and preserve the original distributions.

## Pipeline

1. **Preprocess and split.** Clean the records, profile natural missingness, and split by patient into 218 training, 47 validation, and 47 test patients.
2. **Fit, tune, and mask.** Fit models on the training set and select configurations on the validation set. Evaluate all six methods on the same test masks at 10%, 20%, and 30% empirical missing-at-random (MAR), with 30 masks per rate.
3. **Evaluate and verify.** Compare NRMSE for continuous targets and misclassification rate, balanced accuracy, and F1 for binary targets. Assess distribution preservation with variance error and the Kolmogorov–Smirnov distance. Use paired Wilcoxon tests with Holm correction to compare methods on shared masks, then audit the saved results and generate the report figures.

Use Python 3.12 with NumPy, pandas, SciPy, scikit-learn, Matplotlib 3.9 or later, and threadpoolctl. Run the command below with a new output directory, or follow the [notebook](run_guide.ipynb).

```sh
python run_benchmark.py --input archived_benchmark/input/EP16dat4.csv --output ../benchmark_run
```

## Results

- **Deletion.** Listwise deletion retained 1,150 of 1,945 visits (59.1%) and 150 of 312 complete patient histories (48.1%). [Deletion summary](archived_benchmark/results/deletion/natural_summary.csv)
- **Overall ranking.** KNN and RF-FCS had the best mean ranks across targets and masking rates (2.003 and 2.028, respectively, with lower ranks better). [Overall ranking](archived_benchmark/results/ranking_recomputed.csv)
- **Continuous targets.** KNN had the lowest mean NRMSE for all three targets at 10% masking. At 20%, KNN led for copper and RF-FCS led for bili and albumin. At 30%, RF-FCS led for all three, with mean NRMSE of 0.509 for copper, 0.548 for bili, and 0.893 for albumin. MICE had the lowest mean absolute variance error for bili and albumin at all three masking rates. [Model comparison](archived_benchmark/results/model_comparison.csv) · [Distribution preservation](archived_benchmark/results/statistical_preservation_summary.csv)
- **Binary targets.** For hepato, KNN had the lowest mean misclassification rate at 10% and 20% masking (12.4% and 16.4%). RF-FCS led at 30% (18.6%). Several methods tied for the lowest mean misclassification rate on ascites. [Binary recovery figure](archived_benchmark/results/figures/figure_4_6_binary_recovery_metrics.png)

[Archived results](archived_benchmark/results) · [Wilcoxon–Holm results](archived_benchmark/results/paired_wilcoxon_holm.csv)
