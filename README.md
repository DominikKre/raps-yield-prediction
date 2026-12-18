# Yield Prediction Pipeline

This project showcases a machine learning pipeline for comparing yield-prediction
methods. The underlying dataset is private, so this is a showcase of the
methodology and results rather than a fully reproducible public training run.

## Method

Airflow orchestrates data preparation, parallel model training on Slurm, and
evaluation; MLflow records metrics and model artifacts. The pipeline compares
linear regression, random forest, an MLP, a CNN, and an LSTM.

The MLP uses 23 annual mean weather features. The CNN and LSTM use the daily
weather sequence: 365 days by 23 features. The figure below shows one example
of each representation before model-specific scaling. Heatmap colors are
standardized within each feature for visualization only.

![One example of the weather inputs used by the MLP, CNN, and LSTM](results/final/plots_en/input_sample_english.png)

Models are evaluated with site-year-disjoint splits and five-fold grouped
cross-validation. The model with the lowest validation RMSE is selected and
evaluated on the held-out test set. As the inputs cover the full calendar year,
this is a retrospective comparison, not an in-season forecast.

## Broader research

The research project also tested more advanced approaches, including
encoder-decoder strategies and SOM-based representations of weather data.
These approaches are not part of the model comparison shown below.

## Results

The LSTM achieved the lowest validation RMSE (790.47; R² = 0.192). Its
held-out test RMSE was 907.35 and R² was -0.194. The red star in each plot
marks the test score of the selected model; the points show individual
cross-validation folds.

### RMSE

![RMSE comparison across the five models](results/final/plots_en/rmse_english.png)

### R²

![R-squared comparison across the five models](results/final/plots_en/r2_english.png)
