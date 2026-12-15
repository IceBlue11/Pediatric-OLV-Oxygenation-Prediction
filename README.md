# Pediatric OLV Oxygenation Prediction

Python code for predicting early oxygenation impairment after pediatric one-lung ventilation (OLV). The outcome is a PaO₂/FiO₂ ratio ≤ 300 mmHg 30 minutes after two-lung ventilation resumes.

## Run the analyses

Use Python 3.9 and run the commands below from the repository root. Patient-level data are not distributed. Place authorized copies of the original workbooks in `data/`, preserving the column order.

```bash
python -m pip install -r requirements.txt

# data/original_data_p6e.xlsx (181 patients)
python run_primary_analysis.py
python run_sensitivity_analyses.py

# data/original_data_p8.xlsx (216 screened records)
python run_third_revision.py
python clinical.py
```

Outputs are written to `results/`. For the fitted ridge model, use `frozen_ridge_parameters.csv` with the intercept and C in `third_revision_aggregate.json`.
