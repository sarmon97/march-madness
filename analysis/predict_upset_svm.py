"""
Trains an SVM to classify Round of 64 games as upsets (lower seed wins)
or non-upsets (higher seed wins), using Barttorvik efficiency metrics.

Unlike predict_bracket.py which predicts the winner of every game, this
model focuses specifically on the upset/non-upset decision. Features are
X_del = favorite_X - underdog_X (Team 1 minus Team 2), so a negative delta
means the underdog is actually better on that metric.

Usage:
    python analysis/predict_upset_svm.py --year 2025
    python analysis/predict_upset_svm.py --year 2025 --n-features 5 --cv

Requirements:
    pip install pandas scikit-learn
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.svm import SVC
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

    # upset = 1 if underdog (Team 2, lower seed) wins
    merged["upset"] = (merged["Score 2"] > merged["Score 1"]).astype(int)
    return merged


def select_top_features(train_df: pd.DataFrame, n: int = N_FEATURES) -> list[str]:
    """
    Select the n features with the highest point-biserial correlation between
    X_del = favorite_X - underdog_X and upset outcome, on training data only.
    """
    from scipy import stats
    correlations = {}
    for feat in FEATURES:
        delta = train_df[f"{feat}_t1"] - train_df[f"{feat}_t2"]
        r, _ = stats.pointbiserialr(train_df["upset"], delta)
        correlations[feat] = abs(r)

    ranked = sorted(correlations, key=correlations.get, reverse=True)
    return ranked[:n]


def build_feature_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Build X matrix as [favorite_X - underdog_X] for each selected feature."""
    cols = [df[f"{feat}_t1"] - df[f"{feat}_t2"] for feat in features]
    return np.column_stack(cols)


def train_model(
    train_df: pd.DataFrame, features: list[str]
) -> tuple[SVC, StandardScaler]:
    X = build_feature_matrix(train_df, features)
    y = train_df["upset"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = SVC(kernel="rbf", probability=True, random_state=42)
    model.fit(X_scaled, y)
    return model, scaler


def predict_year(
    target_df: pd.DataFrame,
    model: SVC,
    scaler: StandardScaler,
    features: list[str],
) -> pd.DataFrame:
    X = build_feature_matrix(target_df, features)
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]  # P(upset)

    results = target_df[["Team 1", "Seed 1", "Team 2", "Seed 2"]].copy()
    results["P(upset)"] = probs.round(3)
    results["Predicted winner"] = np.where(probs >= 0.5, results["Team 2"], results["Team 1"])

    if "Score 1" in target_df.columns and target_df["Score 1"].notna().all():
        results["Actual winner"] = np.where(
            target_df["upset"] == 1, results["Team 2"], results["Team 1"]
        )
        results["Correct"] = results["Predicted winner"] == results["Actual winner"]

    return results.sort_values("P(upset)", ascending=False).reset_index(drop=True)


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
    print(f"\n  Mean accuracy: {100*cv_df['Accuracy'].mean():.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Train an SVM to classify upsets vs. non-upsets.")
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
    print(f"Tournament upset predictions — {args.year}")
    print("=" * 70)
    print(results.to_string(index=False))

    if "Correct" in results.columns:
        n = len(results)
        print(f"\nAccuracy: {results['Correct'].sum()}/{n} ({100*results['Correct'].mean():.1f}%)")

    if args.cv:
        print()
        cross_validate(merged, args.n_features)


if __name__ == "__main__":
    main()
