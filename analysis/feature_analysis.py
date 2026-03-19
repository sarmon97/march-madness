"""
Analyzes which Barttorvik efficiency features separate winners from losers
across all Round of 64 games.

For each Barttorvik numeric feature X, this script computes:

    X_del = winner_X - loser_X
            How much better the winning team was on feature X.
            Positive = winners tend to be better on X.

Reports the mean X_del and effect size (mean / std) for each feature,
ranked by absolute effect size.

Usage:
    python analysis/feature_analysis.py

Requirements:
    pip install pandas scipy
"""

import pandas as pd
import numpy as np


DATA_DIR = "data"
TOURNAMENT_FILE = f"{DATA_DIR}/all_tournament_results.csv"
BARTTORVIK_FILE = f"{DATA_DIR}/barttorvik_stats.csv"

# G (games played) excluded — not an efficiency metric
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
    """
    Join Barttorvik stats onto tournament results for both Team 1 and Team 2.
    Drops games where either team has no Barttorvik data (pre-2008 games).
    """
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

    return merged


def add_difference_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute X_del = winner_X - loser_X for each feature.
    Team 1 is always the higher seed; winner is determined by score.
    """
    df = df.copy()
    t1_won = df["Score 1"] > df["Score 2"]

    for feat in FEATURES:
        df[f"{feat}_del"] = np.where(
            t1_won,
            df[f"{feat}_t1"] - df[f"{feat}_t2"],
            df[f"{feat}_t2"] - df[f"{feat}_t1"],
        )

    return df


def effect_size_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each X_del = winner_X - loser_X, compute mean, std, and effect size
    (mean / std). Sorted by absolute effect size descending.
    """
    rows = []
    for feat in FEATURES:
        col = f"{feat}_del"
        series = df[col].dropna()
        mean = series.mean()
        std = series.std()
        effect = mean / std if std > 0 else np.nan
        rows.append({
            "Feature": feat,
            "Mean (winner - loser)": round(mean, 3),
            "Std": round(std, 3),
            "Effect size (d)": round(effect, 3),
        })

    result = pd.DataFrame(rows)
    result = result.reindex(result["Effect size (d)"].abs().sort_values(ascending=False).index)
    return result.reset_index(drop=True)


def main():
    tourn, bart = load_data()

    merged = join_barttorvik(tourn, bart)
    print(f"Games after joining Barttorvik data: {len(merged)}\n")

    df = add_difference_cols(merged)

    print("=" * 60)
    print("Feature separation: winner_X - loser_X")
    print("(sorted by absolute effect size)")
    print("=" * 60)
    print(effect_size_table(df).to_string(index=False))


if __name__ == "__main__":
    main()
