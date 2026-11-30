# DACS longitudinal imputation benchmark

The benchmark compares Mean, Median, Mode, KNN, MICE, and RF-FCS at 10%, 20%, and 30% empirical MAR masking.

Run with Python 3.12 and NumPy, pandas, SciPy, scikit-learn, Matplotlib, and threadpoolctl. Matplotlib 3.9 or later is required for the boxplot labels. Open `run_guide.ipynb` for the interactive workflow.

```sh
python run_benchmark.py --input archived_benchmark/input/EP16dat4.csv --output ../benchmark_run
```

The output directory must be new. For a completed run, `python run_benchmark.py --finish --output ../benchmark_run` reruns integrity checks, comparisons, deletion analysis, and figure generation.

The submitted benchmark is under `archived_benchmark`. In its `input` directory, `EP16dat4.csv` is the raw dataset and `EP16dat4.sha256` is its integrity checksum. Its cleaned data and split files are in `results/preprocessing` inside that archive. Its `results/paired_wilcoxon_holm.csv` was computed from the archived scores using the same pipeline step as a fresh run.

The Wilcoxon test is two-sided and pairs methods on the same 30 masks for each target and masking rate. It uses NRMSE for continuous targets and MCR for binary targets. Holm correction applies to the 15 method pairs within each mechanism, masking rate, and target. These are comparisons across masks of a fixed test cohort.

The archive retains the original runtime metadata. Fresh runs with different dependency versions can produce different MICE and RF-FCS metrics.
