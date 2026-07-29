# How to run the project

Open a terminal in the project folder and run:

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m src.model_pipeline
py -3 -m streamlit run app.py
```

If `py` is unavailable, replace `py -3` with `python`.

The app uses `data/startup_data_cleaned.csv`. Do not rename or move this file unless you also update `DATA_PATH` in `src/model_pipeline.py`.

Use the sidebar **Retrain all 4 models** button whenever you change the dataset.

The prediction form uses features that exist in the real dataset, including funding, funding rounds, startup age at funding, relationships, milestones, category, state and investor/funding-round indicators.
