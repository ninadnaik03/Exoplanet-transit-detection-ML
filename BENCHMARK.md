## Reproducible candidate-ranking benchmark

The original notebook and its exploratory results are retained. The new offline
benchmark compares a class-weighted raw-flux logistic model with a random forest
over light-curve morphology (robustly normalized dip depth, duration proxies,
variability and moving-average minima). The feature approach assumes equally
spaced samples; it does not estimate physical transit duration or orbital period.

From the repository root:

```bash
python -m pip install -r requirements.txt
python evaluate.py exoTrain.csv --test exoTest.csv --output evaluation.json
python -m unittest discover -s tests
```

Both CSVs must have a `LABEL` column (1 = non-transit, 2 = transit) and matching
flux columns in chronological order. Supply the data locally; no data are downloaded
or bundled. Without `--test`, data are split into stratified 60/20/20 training,
validation and test sets. With an external test file, only training data are split
80/20 for model fitting and validation. The caller must ensure the external sample
does not contain repeated stars from training; the format has no source identifier.

Preprocessing is fit inside the raw-flux model pipeline, thresholds are chosen by
validation F2, and the recommended baseline is selected by validation average
precision. The report contains test AP, ROC AUC, Brier score, precision, recall,
F2, and confusion counts at the frozen thresholds. Probabilities are model scores,
not calibrated astrophysical probabilities. The benchmark has synthetic regression
tests; new performance on the observational dataset has not yet been measured.
