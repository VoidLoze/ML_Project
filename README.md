# Who to call next? Term-deposit scoring on the UCI Bank Marketing data

MSc Machine Learning group project, team Pocket (Novikov Nikita, Nurlanov Yernur, Adilov Amir).

Research question: without the leaking `duration` variable, do the five macroeconomic indicators improve the
out-of-time PR-AUC of term-deposit subscription models on the latest 20% of calls, and does the effect depend on the model?

The data are in date order, so the first 80% of the rows are used for training and tuning (time-ordered folds) and the last
20% are a locked test set that is scored once per model.

## Files

| File or folder | What it is |
|---|---|
| `app.py` | Streamlit app: score one client or a CSV list, call/skip decision for a chosen budget, SHAP waterfall |
| `bank_features.py` | Shared code: data loading, feature engineering transformers, Pipeline builder, metrics, SHAP helper |
| `models/app_bundle.joblib` | Fitted Pipeline of the best model plus the reference scores used by the app |
| `models/*.csv` | Result tables used in the report |
| `data/bank-additional-full.csv` | UCI Bank Marketing data (semicolon separated) |
| `data/demo_rows.csv` | 300 real test-period calls for the app's example selector |
| `notebooks/24_Week2_FeatureEngineering.ipynb` | Week 2: feature summary, engineering, selection, PCA, final Pipeline |
| `notebooks/24_Week3_Modelling.ipynb` | Week 3: five tuned models, comparison table |
| `notebooks/24_Week4_Analysis.ipynb` | Week 4: macro experiment, ablation, SHAP, error analysis, export |
| `figures/` | Plots used in the report and slides |
| `backup/demo_backup.html` | Static copy of the demo (for the case the live app fails) |

## Run the app locally

```
pip install -r requirements.txt
streamlit run app.py
```

Python 3.12 was used. The notebooks need `requirements-notebooks.txt` and should be run in the order
Week 2, Week 3, Week 4 (Week 4 reads the file written by Week 3).

## Links

- Repository: https://github.com/VoidLoze/ML_Project
- Live app: https://mlproject-5ey9ukzfhbpx3q2zeyqeeh.streamlit.app

## Deploy

Push the repository to GitHub, then on https://share.streamlit.io choose the repository, the branch `main`
and the main file `app.py`. In the advanced settings pick Python 3.12.
