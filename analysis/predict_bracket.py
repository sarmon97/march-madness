"""
Predicts tournament outcomes for a given year using Linear Discriminant Analysis
trained on all other available years of Barttorvik + tournament data.

Two models are trained, one per round group:
    early: R64, R32
    late:  S16, E8, F4, NCG

Each model uses a pipeline: StandardScaler → LDA. With binary classification
(win/loss), LDA produces a single discriminant direction that maximizes
separation between the two classes — unlike PCA which is unsupervised, LDA
is outcome-aware. LDA also serves directly as the classifier, so no separate
logistic regression step is needed.

Usage:
    python analysis/predict_bracket.py --year 2025
    python analysis/predict_bracket.py --year 2025 --cv

Requirements:
    pip install pandas scikit-learn
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = "data"
TOURNAMENT_FILE = f"{DATA_DIR}/all_tournament_results.csv"
BARTTORVIK_FILE = f"{DATA_DIR}/barttorvik_stats.csv"

ROUND_GROUPS = {
    "R64": "early", "R32": "early",
    "S16": "late",  "E8": "late", "F4": "late", "NCG": "late",
}

ROUND_ORDER = ["R64", "R32", "S16", "E8", "F4", "NCG"]

FEATURES = [
    "AdjOE", "AdjDE", "Barthag",
    "EFG%", "EFGD%", "TOR", "TORD", "ORB", "DRB", "FTR", "FTRD",
    "2P%", "2P%D", "3P%", "3P%D", "3PR", "3PRD",
    "Tempo", "WAB",
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    tourn = pd.read_csv(TOURNAMENT_FILE)
    bart = pd.read_csv(BARTTORVIK_FILE)
    return tourn, bart


def join_barttorvik(tourn: pd.DataFrame, bart: pd.DataFrame) -> pd.DataFrame:
    """Join Barttorvik stats onto tournament results for both teams."""
    bart_cols = ["Team", "Year"] + FEATURES
    bart = bart[bart_cols].copy()

    merged = tourn.merge(
        bart.add_suffix("_t1").rename(columns={"Team_t1": "Team 1", "Year_t1": "Year"}),
        on=["Team 1", "Year"],
        how="inner",
    ).merge(
        bart.add_suffix("_t2").rename(columns={"Team_t2": "Team 2", "Year_t2": "Year"}),
        on=["Team 2", "Year"],
        how="inner",
    )

    merged["t1_win"] = (merged["Score 1"] > merged["Score 2"]).astype(int)
    return merged


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build X matrix as [X_t1 - X_t2] for all features."""
    cols = [df[f"{feat}_t1"] - df[f"{feat}_t2"] for feat in FEATURES]
    return np.column_stack(cols)


def _train_single(group_df: pd.DataFrame) -> Pipeline:
    X = build_feature_matrix(group_df)
    y = group_df["t1_win"].values
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lda",    LinearDiscriminantAnalysis()),
    ])
    pipeline.fit(X, y)
    return pipeline


def train_models(train_df: pd.DataFrame) -> dict[str, Pipeline]:
    """Train one PCA + logistic regression pipeline per round group."""
    models = {}
    for group in ("early", "late"):
        group_df = train_df[train_df["Round"].map(ROUND_GROUPS) == group]
        models[group] = _train_single(group_df)
    return models


def predict_year(
    target_df: pd.DataFrame,
    models: dict[str, Pipeline],
) -> pd.DataFrame:
    chunks = []
    for group in ("early", "late"):
        group_df = target_df[target_df["Round"].map(ROUND_GROUPS) == group]
        if group_df.empty:
            continue
        probs = models[group].predict_proba(build_feature_matrix(group_df))[:, 1]

        chunk = group_df[["Round", "Team 1", "Seed 1", "Team 2", "Seed 2"]].copy()
        chunk["P(Team 1 wins)"] = probs.round(3)
        chunk["Predicted winner"] = np.where(probs >= 0.5, chunk["Team 1"], chunk["Team 2"])

        if target_df["Score 1"].notna().all():
            chunk["Actual winner"] = np.where(
                group_df["t1_win"] == 1, chunk["Team 1"], chunk["Team 2"]
            )
            chunk["Correct"] = chunk["Predicted winner"] == chunk["Actual winner"]

        chunks.append(chunk)

    results = pd.concat(chunks)
    results["_order"] = results["Round"].map({r: i for i, r in enumerate(ROUND_ORDER)})
    results = results.sort_values(["_order", "P(Team 1 wins)"]).drop(columns="_order")
    return results.reset_index(drop=True)


def cross_validate(merged: pd.DataFrame) -> None:
    """Leave-one-year-out cross-validation across all available years."""
    years = sorted(merged["Year"].unique())
    rows = []
    for year in years:
        train_df = merged[merged["Year"] != year]
        target_df = merged[merged["Year"] == year].copy()

        models = train_models(train_df)
        results = predict_year(target_df, models)

        correct = int(results["Correct"].sum())
        total = len(results)
        rows.append({"Year": year, "Correct": correct, "Total": total,
                     "Accuracy": correct / total})

    cv_df = pd.DataFrame(rows)
    print("Leave-one-year-out cross-validation")
    print("=" * 40)
    for _, row in cv_df.iterrows():
        print(f"  {int(row['Year'])}: {int(row['Correct'])}/{int(row['Total'])} "
              f"({100*row['Accuracy']:.1f}%)")
    print(f"\n  Mean accuracy: {100*cv_df['Accuracy'].mean():.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Predict tournament outcomes using PCA + logistic regression.")
    parser.add_argument("--year", type=int, required=True, help="Target tournament year")
    parser.add_argument("--cv", action="store_true",
                        help="Run leave-one-year-out cross-validation")
    args = parser.parse_args()

    tourn, bart = load_data()
    merged = join_barttorvik(tourn, bart)

    available_years = sorted(merged["Year"].unique())
    if args.year not in available_years:
        raise ValueError(
            f"No data available for {args.year}. "
            f"Available years: {available_years[0]}–{available_years[-1]}"
        )

    train_df = merged[merged["Year"] != args.year]
    target_df = merged[merged["Year"] == args.year].copy()

    print(f"Using LDA on {len(FEATURES)} features, "
          f"per round group (early: R64/R32, late: S16+)\n")

    models = train_models(train_df)

    results = predict_year(target_df, models)
    print(f"Tournament predictions — {args.year}")
    print("=" * 70)
    print(results.to_string(index=False))

    if "Correct" in results.columns:
        n = len(results)
        print(f"\nAccuracy: {results['Correct'].sum()}/{n} ({100*results['Correct'].mean():.1f}%)")

    if args.cv:
        print()
        cross_validate(merged)


if __name__ == "__main__":
    main()
