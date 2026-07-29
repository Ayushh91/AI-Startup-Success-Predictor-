# AI Startup Success Predictor

Machine Learning mini-project using the cleaned **Startup Success Prediction** dataset.

## Dataset
- Records: 922
- Cleaned columns: 38
- Target: `startup_status`
- `1` = successful/acquired
- `0` = failed/closed
- No missing values in the bundled cleaned CSV.

## Required models implemented
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost

The data is split 80% training / 20% testing using stratification. Models are compared using Accuracy, Precision, Recall, F1 Score and ROC-AUC. Confusion matrices are also stored and displayed.

## Run

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m src.model_pipeline
py -3 -m streamlit run app.py
```

The first command installs dependencies. The second retrains all four models. The third starts the Streamlit application.

## Important files
- `data/startup_data_cleaned.csv` — cleaned real dataset
- `src/model_pipeline.py` — preprocessing, training, evaluation and prediction
- `app.py` — Streamlit application
- `notebooks/models/metrics.json` — latest evaluation results
- `notebooks/models/startup_success_model.joblib` — selected trained model


## EDA / Jupyter Notebook

A complete notebook is included at:

`notebooks/startup_analysis.ipynb`

Open it in VS Code with the Microsoft Python + Jupyter extensions and select Python 3.

If you do not want to use Jupyter, generate all required EDA graphs with:

```powershell
py -3 eda.py
```

The images will be saved automatically in `eda_outputs/`.
