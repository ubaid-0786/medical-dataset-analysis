from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = BASE_DIR / "images"
IMAGE_DIR.mkdir(exist_ok=True)

def load_data():
    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame.copy()
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    return df

def analyze(df):
    print("\n=== DATASET SHAPE ===")
    print(df.shape)
    print("\n=== FIRST 5 ROWS ===")
    print(df.head())
    print("\n=== MISSING VALUES ===")
    print(df.isnull().sum().sort_values(ascending=False).head(10))
    print("\n=== NUMERIC SUMMARY ===")
    print(df.describe().T)
    print("\n=== DIAGNOSIS COUNTS ===")
    print(df["diagnosis"].value_counts())

    numeric = df.select_dtypes(include=np.number)
    correlations = numeric.corr()["target"].drop("target").abs().sort_values(ascending=False)
    print("\n=== TOP FEATURES CORRELATED WITH TARGET ===")
    print(correlations.head(10))

def create_charts(df):
    counts = df["diagnosis"].value_counts()
    plt.figure(figsize=(7, 5))
    counts.plot(kind="bar")
    plt.title("Diagnosis Distribution")
    plt.xlabel("Diagnosis")
    plt.ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "diagnosis_distribution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    for label, group in df.groupby("diagnosis"):
        plt.scatter(group["mean radius"], group["mean texture"], alpha=0.6, label=label)
    plt.title("Mean Radius vs Mean Texture")
    plt.xlabel("Mean Radius")
    plt.ylabel("Mean Texture")
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "radius_vs_texture.png", dpi=200)
    plt.close()

    features = ["mean radius", "mean texture", "mean perimeter", "mean area"]
    grouped = df.groupby("diagnosis")[features].mean()
    grouped.T.plot(kind="bar", figsize=(9, 6))
    plt.title("Average Feature Values by Diagnosis")
    plt.xlabel("Feature")
    plt.ylabel("Average Value")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "feature_comparison.png", dpi=200)
    plt.close()

def main():
    df = load_data()
    analyze(df)
    create_charts(df)
    print(f"\nAnalysis complete. Charts saved in: {IMAGE_DIR}")

if __name__ == "__main__":
    main()
