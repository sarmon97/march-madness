"""
Predicts Round of 64 outcomes for a given year using logistic regression
trained on all other available years of Barttorvik + tournament data.

Feature selection:
    The 5 Barttorvik efficiency features with the highest effect size
    (|mean(winner_X - loser_X)| / std) are selected from the training set only,
    avoiding leakage from the target year.

Model input:
    For each game, the feature vector is [X_t1 - X_t2] for the top 5 features,
    where Team 1 is always the higher seed. The model predicts P(Team 1 wins).

Usage:
    python analysis/predict_bracket.py --year 2025

Requirements:
    pip install pandas scikit-learn
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


DATA_DIR = "data"
TOURNAMENT_FILE = f"{DATA_DIR}/all_tournament_results.csv"
BARTTORVIK_FILE = f"{DATA_DIR}/barttorvik_stats.csv"

N_FEATURES = 5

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


def select_top_features(train_df: pd.DataFrame, n: int = N_FEATURES) -> list[str]:
    """
    Select the n features with the highest effect size on the training set.
    Effect size = |mean(winner_X - loser_X)| / std, computed on training data only.
    """
    t1_won = train_df["t1_win"] == 1
    effect_sizes = {}
    for feat in FEATURES:
        winner_vals = np.where(t1_won, train_df[f"{feat}_t1"], train_df[f"{feat}_t2"])
        loser_vals  = np.where(t1_won, train_df[f"{feat}_t2"], train_df[f"{feat}_t1"])
        delta = winner_vals - loser_vals
        std = delta.std()
        effect_sizes[feat] = abs(delta.mean() / std) if std > 0 else 0.0

    ranked = sorted(effect_sizes, key=effect_sizes.get, reverse=True)
    return ranked[:n]


def build_feature_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Build X matrix as [X_t1 - X_t2] for each selected feature."""
    cols = [df[f"{feat}_t1"] - df[f"{feat}_t2"] for feat in features]
    return np.column_stack(cols)


def train_model(
    train_df: pd.DataFrame, features: list[str]
) -> tuple[LogisticRegression, StandardScaler]:
    X = build_feature_matrix(train_df, features)
    y = train_df["t1_win"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)
    return model, scaler


def predict_year(
    target_df: pd.DataFrame,
    model: LogisticRegression,
    scaler: StandardScaler,
    features: list[str],
) -> pd.DataFrame:
    X = build_feature_matrix(target_df, features)
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]  # P(Team 1 wins)

    results = target_df[["Team 1", "Seed 1", "Team 2", "Seed 2"]].copy()
    results["P(Team 1 wins)"] = probs.round(3)
    results["Predicted winner"] = np.where(probs >= 0.5, results["Team 1"], results["Team 2"])

    # Include actual outcome if scores are available
    if "Score 1" in target_df.columns and target_df["Score 1"].notna().all():
        results["Actual winner"] = np.where(
            target_df["t1_win"] == 1, results["Team 1"], results["Team 2"]
        )
        results["Correct"] = results["Predicted winner"] == results["Actual winner"]

    return results.sort_values("P(Team 1 wins)").reset_index(drop=True)


def cross_validate(merged: pd.DataFrame, n_features: int = N_FEATURES) -> None:
    """Leave-one-year-out cross-validation across all available years."""
    years = sorted(merged["Year"].unique())
    rows = []
    for year in years:
        train_df = merged[merged["Year"] != year]
        target_df = merged[merged["Year"] == year].copy()

        features = select_top_features(train_df, n_features)
        model, scaler = train_model(train_df, features)
        results = predict_year(target_df, model, scaler, features)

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
    mean_acc = cv_df["Accuracy"].mean()
    print(f"\n  Mean accuracy: {100*mean_acc:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Predict Round of 64 outcomes for a given year.")
    parser.add_argument("--year", type=int, required=True, help="Target tournament year")
    parser.add_argument("--n-features", type=int, default=N_FEATURES, help="Number of top features to use (default 5)")
    parser.add_argument("--cv", action="store_true", help="Run leave-one-year-out cross-validation")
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

    top_features = select_top_features(train_df, args.n_features)
    print(f"Top {args.n_features} features (selected from training data):")
    for i, feat in enumerate(top_features, 1):
        print(f"  {i}. {feat}")
    print()

    model, scaler = train_model(train_df, top_features)

    results = predict_year(target_df, model, scaler, top_features)
    print(f"Tournament predictions — {args.year}")
    print("=" * 70)
    print(results.to_string(index=False))

    if "Correct" in results.columns:
        accuracy = results["Correct"].mean()
        n = len(results)
        print(f"\nAccuracy: {results['Correct'].sum()}/{n} ({100*accuracy:.1f}%)")

    if args.cv:
        print()
        cross_validate(merged, args.n_features)


if __name__ == "__main__":
    main()
