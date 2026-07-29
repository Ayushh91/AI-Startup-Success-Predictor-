"""Standalone EDA script. Run with: py -3 eda.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "data" / "startup_data_cleaned.csv")
OUT = ROOT / "eda_outputs"
OUT.mkdir(exist_ok=True)

print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Duplicates:", df.duplicated().sum())
print(df["startup_status"].value_counts())

def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close()

counts = df["startup_status"].value_counts().sort_index()
plt.figure(figsize=(6,4)); plt.bar(["Failed (0)", "Successful (1)"], counts.values)
plt.title("Startup Status Distribution"); plt.ylabel("Startups"); save("01_status_distribution.png")

plt.figure(figsize=(8,4)); plt.hist(np.log1p(df["funding_total_usd"]), bins=30)
plt.title("Funding Distribution"); plt.xlabel("log(1 + Funding USD)"); save("02_funding_histogram.png")

plt.figure(figsize=(7,4)); sns.boxplot(data=df, x="startup_status", y=np.log1p(df["funding_total_usd"]))
plt.title("Funding by Startup Status"); save("03_funding_boxplot.png")

top = df["category_code"].value_counts().head(10)
plt.figure(figsize=(9,5)); top.sort_values().plot(kind="barh")
plt.title("Top 10 Startup Categories"); save("04_categories.png")

plt.figure(figsize=(8,5))
for status, g in df.groupby("startup_status"):
    plt.scatter(g["funding_rounds"], np.log1p(g["funding_total_usd"]), alpha=.55, label=f"Status {status}")
plt.title("Funding Rounds vs Total Funding"); plt.xlabel("Funding Rounds")
plt.ylabel("log(1 + Funding USD)"); plt.legend(); save("05_scatter.png")

cols = ["funding_total_usd","funding_rounds","age_first_funding_year","age_last_funding_year",
        "relationships","milestones","avg_participants","has_VC","has_angel","has_roundA",
        "has_roundB","has_roundC","has_roundD","is_top500","funding_per_round",
        "funding_duration_years","startup_status"]
plt.figure(figsize=(13,9)); sns.heatmap(df[cols].corr(), cmap="coolwarm", center=0)
plt.title("Correlation Heatmap"); save("06_correlation_heatmap.png")

print("EDA complete. Graphs saved in:", OUT)
