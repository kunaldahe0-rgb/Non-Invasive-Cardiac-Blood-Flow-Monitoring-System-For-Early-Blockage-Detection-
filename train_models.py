"""Train and compare the 8 classifiers used in the project.

Usage:
    python ml/train_models.py --data ml/data/heart.csv --target target

The CSV must contain numeric feature columns (for example age, SpO2, heart rate,
blood pressure) and one label column given by --target. The script prints
accuracy, precision, recall and F1 for each model, saves a bar chart and saves
the best model (by accuracy) with joblib.
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    def make_xgb(seed):
        return XGBClassifier(n_estimators=200, eval_metric="logloss", random_state=seed)
except ImportError:  # fall back to scikit-learn gradient boosting
    def make_xgb(seed):
        return GradientBoostingClassifier(random_state=seed)


def build_models(seed):
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Naive Bayes": GaussianNB(),
        "Support Vector Machine": make_pipeline(StandardScaler(), SVC(random_state=seed)),
        "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed),
        "XGBoost": make_xgb(seed),
        "Neural Network": make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=seed)
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="path to the dataset CSV")
    p.add_argument("--target", required=True, help="name of the label column")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="ml/models", help="output folder")
    args = p.parse_args()

    df = pd.read_csv(args.data).dropna()
    if args.target not in df.columns:
        raise SystemExit(f"Column '{args.target}' not found. Columns: {list(df.columns)}")
    X, y = df.drop(columns=[args.target]), df[args.target]

    stratify = y if y.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=stratify
    )

    rows, fitted = [], {}
    for name, model in build_models(args.seed).items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_te, pred),
                "Precision": precision_score(y_te, pred, average="weighted", zero_division=0),
                "Recall": recall_score(y_te, pred, average="weighted", zero_division=0),
                "F1": f1_score(y_te, pred, average="weighted", zero_division=0),
            }
        )
        fitted[name] = model

    res = pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    print(res.round(4).to_string(index=False))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "model_comparison.csv", index=False)

    plt.figure(figsize=(11, 5))
    plt.bar(res["Model"], res["Accuracy"] * 100)
    plt.ylabel("Accuracy (%)")
    plt.xticks(rotation=30, ha="right")
    plt.title("Model accuracy comparison")
    plt.tight_layout()
    plt.savefig(out / "accuracy_comparison.png", dpi=150)

    best = res.loc[0, "Model"]
    joblib.dump(fitted[best], out / "best_model.joblib")
    print(f"\nBest model: {best}  -> saved to {out / 'best_model.joblib'}")


if __name__ == "__main__":
    main()
