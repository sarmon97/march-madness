"""
Predicts all rounds of the 2026 NCAA Tournament using LDA trained on
2008–2025 historical data, simulating the bracket round by round.

Bracket structure (from ESPN):
    - 4 regions: East, West, South, Midwest
    - F4 pairings: East vs West, South vs Midwest
    - Within each region, consecutive R64 game winners pair for R32, and so on

Usage:
    python analysis/predict_2026.py

Requirements:
    pip install pandas scikit-learn
    data/barttorvik_stats.csv        (2008–2025)
    data/barttorvik_2026.csv         (run: python scrapers/barttorvik_scraper.py --start 2026 --end 2026 --output data/barttorvik_2026.csv)
    data/all_tournament_results.csv
"""

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = "data"
TOURNAMENT_FILE = f"{DATA_DIR}/all_tournament_results.csv"
BARTTORVIK_FILE = f"{DATA_DIR}/barttorvik_stats.csv"
BARTTORVIK_2026_FILE = f"{DATA_DIR}/barttorvik_2026.csv"

ROUND_GROUPS = {
    "R64": "early", "R32": "early",
    "S16": "late",  "E8": "late", "F4": "late", "NCG": "late",
}

FEATURES = [
    "AdjOE", "AdjDE", "Barthag",
    "EFG%", "EFGD%", "TOR", "TORD", "ORB", "DRB", "FTR", "FTRD",
    "2P%", "2P%D", "3P%", "3P%D", "3PR", "3PRD",
    "Tempo", "WAB",
]

ESPN_TO_BARTTORVIK = {
    "St John's":      "St. John's (NY)",
    "CA Baptist":     "Cal Baptist",
    "Michigan St":    "Michigan State",
    "N Dakota St":    "North Dakota State",
    "Long Island":    "LIU",
    "Hawai'i":        "Hawaii",
    "Kennesaw St":    "Kennesaw State",
    "Miami":          "Miami (FL)",
    "Queens":         "Queens",
    "North Carolina": "UNC",
    "Penn":           "Penn",
    "Saint Mary's":   "Saint Mary's",
    "Prairie View":   "Prairie View A&M",
    "Miami OH":       "Miami (OH)",
    "Wright St":      "Wright State",
    "Tennessee St":   "Tennessee State",
}

# R64 games grouped by region, in bracket order.
# Consecutive pairs of games feed into the same R32 game.
# Format: (seed1, team1, seed2, team2)
R64_BRACKET = {
    "East": [
        (1, "Duke",        16, "Siena"),
        (8, "Ohio State",   9, "TCU"),
        (5, "St John's",   12, "Northern Iowa"),
        (4, "Kansas",      13, "CA Baptist"),
        (6, "Louisville",  11, "South Florida"),
        (3, "Michigan St", 14, "N Dakota St"),
        (7, "UCLA",        10, "UCF"),
        (2, "UConn",       15, "Furman"),
    ],
    "West": [
        (1, "Arizona",    16, "Long Island"),
        (8, "Villanova",   9, "Utah State"),
        (5, "Wisconsin",  12, "High Point"),
        (4, "Arkansas",   13, "Hawai'i"),
        (6, "BYU",        11, "Texas"),
        (3, "Gonzaga",    14, "Kennesaw St"),
        (7, "Miami",      10, "Missouri"),
        (2, "Purdue",     15, "Queens"),
    ],
    "South": [
        (1, "Florida",        16, "Prairie View"),
        (8, "Clemson",         9, "Iowa"),
        (5, "Vanderbilt",     12, "McNeese"),
        (4, "Nebraska",       13, "Troy"),
        (6, "North Carolina", 11, "VCU"),
        (3, "Illinois",       14, "Penn"),
        (7, "Saint Mary's",   10, "Texas A&M"),
        (2, "Houston",        15, "Idaho"),
    ],
    "Midwest": [
        (1, "Michigan",    16, "Howard"),
        (8, "Georgia",      9, "Saint Louis"),
        (5, "Texas Tech",  12, "Akron"),
        (4, "Alabama",     13, "Hofstra"),
        (6, "Tennessee",   11, "Miami OH"),
        (3, "Virginia",    14, "Wright St"),
        (7, "Kentucky",    10, "Santa Clara"),
        (2, "Iowa State",  15, "Tennessee St"),
    ],
}

# F4: which regions play each other
F4_PAIRINGS = [("East", "South"), ("West", "Midwest")]


def normalize(name: str) -> str:
    return ESPN_TO_BARTTORVIK.get(name, name)


# ---------------------------------------------------------------------------
# Data loading and model training
# ---------------------------------------------------------------------------

def load_training_data() -> pd.DataFrame:
    tourn = pd.read_csv(TOURNAMENT_FILE)
    bart = pd.read_csv(BARTTORVIK_FILE)[["Team", "Year"] + FEATURES]

    merged = tourn.merge(
        bart.add_suffix("_t1").rename(columns={"Team_t1": "Team 1", "Year_t1": "Year"}),
        on=["Team 1", "Year"], how="inner",
    ).merge(
        bart.add_suffix("_t2").rename(columns={"Team_t2": "Team 2", "Year_t2": "Year"}),
        on=["Team 2", "Year"], how="inner",
    )
    merged["t1_win"] = (merged["Score 1"] > merged["Score 2"]).astype(int)
    return merged


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([df[f"{feat}_t1"] - df[f"{feat}_t2"] for feat in FEATURES])


def train_models(train_df: pd.DataFrame) -> dict[str, Pipeline]:
    models = {}
    for group in ("early", "late"):
        group_df = train_df[train_df["Round"].map(ROUND_GROUPS) == group]
        X = build_feature_matrix(group_df)
        y = group_df["t1_win"].values
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("lda",    LinearDiscriminantAnalysis()),
        ])
        pipeline.fit(X, y)
        models[group] = pipeline
    return models


def load_bart_2026() -> pd.DataFrame:
    return pd.read_csv(BARTTORVIK_2026_FILE).set_index("Team")[FEATURES]


# ---------------------------------------------------------------------------
# Bracket simulation
# ---------------------------------------------------------------------------

def predict_game(
    team1: str, seed1: int,
    team2: str, seed2: int,
    round_label: str,
    bart: pd.DataFrame,
    models: dict[str, Pipeline],
) -> tuple[float, str, int]:
    """
    Returns (prob_team1_wins, predicted_winner_name, predicted_winner_seed).
    Falls back to seed if a team is missing from Barttorvik.
    """
    group = ROUND_GROUPS[round_label]
    if team1 not in bart.index or team2 not in bart.index:
        missing = [t for t in [team1, team2] if t not in bart.index]
        print(f"  WARNING: no Barttorvik data for {missing}, defaulting to seed.")
        winner = team1 if seed1 < seed2 else team2
        winner_seed = seed1 if seed1 < seed2 else seed2
        return (1.0 if winner == team1 else 0.0, winner, winner_seed)

    row = pd.DataFrame({
        f"{feat}_t1": [bart.loc[team1, feat]] for feat in FEATURES
    } | {
        f"{feat}_t2": [bart.loc[team2, feat]] for feat in FEATURES
    })
    prob = models[group].predict_proba(build_feature_matrix(row))[0, 1]
    if prob >= 0.5:
        return prob, team1, seed1
    else:
        return prob, team2, seed2


def simulate_region(
    region: str,
    games: list[tuple],
    bart: pd.DataFrame,
    models: dict[str, Pipeline],
) -> tuple[list[dict], str, int]:
    """
    Simulate all rounds within a region. Returns (all_game_results, champion_name, champion_seed).
    """
    all_results = []
    current_round = []

    # Build R64 entries: (seed1, name1, seed2, name2)
    for seed1, name1, seed2, name2 in games:
        current_round.append((seed1, normalize(name1), seed2, normalize(name2)))

    for round_label in ("R64", "R32", "S16", "E8"):
        round_results = []
        winners = []
        for entry in current_round:
            seed1, t1, seed2, t2 = entry
            prob, winner, winner_seed = predict_game(
                t1, seed1, t2, seed2, round_label, bart, models
            )
            loser = t2 if winner == t1 else t1
            loser_seed = seed2 if winner == t1 else seed1
            round_results.append({
                "Region": region,
                "Round": round_label,
                "Team 1": t1, "Seed 1": seed1,
                "Team 2": t2, "Seed 2": seed2,
                "P(T1 wins)": round(prob, 3),
                "Winner": winner, "Winner seed": winner_seed,
                "Upset": winner_seed > loser_seed,
            })
            winners.append((winner_seed, winner))

        all_results.extend(round_results)

        if len(winners) == 1:
            break

        # Pair consecutive winners for next round
        next_round = []
        for i in range(0, len(winners), 2):
            s1, w1 = winners[i]
            s2, w2 = winners[i + 1]
            if s1 <= s2:
                next_round.append((s1, w1, s2, w2))
            else:
                next_round.append((s2, w2, s1, w1))
        current_round = next_round

    # The single remaining team is the regional champion
    champ_seed, champ_name = winners[0]
    return all_results, champ_name, champ_seed


def simulate_final_four(
    region_champs: dict[str, tuple],
    bart: pd.DataFrame,
    models: dict[str, Pipeline],
) -> list[dict]:
    """
    Simulate F4 and NCG. region_champs = {region: (name, seed)}.
    """
    results = []
    f4_winners = []

    for r1, r2 in F4_PAIRINGS:
        t1, s1 = region_champs[r1]
        t2, s2 = region_champs[r2]
        if s1 > s2:
            t1, s1, t2, s2 = t2, s2, t1, s1
        prob, winner, winner_seed = predict_game(t1, s1, t2, s2, "F4", bart, models)
        loser = t2 if winner == t1 else t1
        loser_seed = s2 if winner == t1 else s1
        results.append({
            "Region": f"{r1}/{r2}",
            "Round": "F4",
            "Team 1": t1, "Seed 1": s1,
            "Team 2": t2, "Seed 2": s2,
            "P(T1 wins)": round(prob, 3),
            "Winner": winner, "Winner seed": winner_seed,
            "Upset": winner_seed > loser_seed,
        })
        f4_winners.append((winner_seed, winner))

    # NCG
    (s1, t1), (s2, t2) = sorted(f4_winners, key=lambda x: x[0])[:1] + \
                          sorted(f4_winners, key=lambda x: x[0])[1:]
    if s1 > s2:
        t1, s1, t2, s2 = t2, s2, t1, s1
    prob, winner, winner_seed = predict_game(t1, s1, t2, s2, "NCG", bart, models)
    results.append({
        "Region": "Championship",
        "Round": "NCG",
        "Team 1": t1, "Seed 1": s1,
        "Team 2": t2, "Seed 2": s2,
        "P(T1 wins)": round(prob, 3),
        "Winner": winner, "Winner seed": winner_seed,
        "Upset": False,
    })
    return results


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

ROUND_DISPLAY = {
    "R64": "ROUND OF 64",
    "R32": "ROUND OF 32",
    "S16": "SWEET 16",
    "E8":  "ELITE 8",
    "F4":  "FINAL FOUR",
    "NCG": "NATIONAL CHAMPIONSHIP",
}


def display_results(all_results: list[dict]) -> None:
    df = pd.DataFrame(all_results)
    rounds = ["R64", "R32", "S16", "E8", "F4", "NCG"]

    for round_label in rounds:
        rdf = df[df["Round"] == round_label]
        if rdf.empty:
            continue
        print(f"\n{'=' * 65}")
        print(f"  {ROUND_DISPLAY[round_label]}")
        print(f"{'=' * 65}")

        for region in rdf["Region"].unique():
            reg_df = rdf[rdf["Region"] == region]
            if round_label not in ("F4", "NCG"):
                print(f"\n  {region.upper()}")
            for _, row in reg_df.iterrows():
                upset_flag = " *** UPSET ***" if row["Upset"] else ""
                fav_wins = row["P(T1 wins)"] >= 0.5
                p_winner = row["P(T1 wins)"] if fav_wins else 1 - row["P(T1 wins)"]
                print(
                    f"    ({int(row['Seed 1'])}) {row['Team 1']:<22} vs "
                    f"({int(row['Seed 2'])}) {row['Team 2']:<22} "
                    f"→ {row['Winner']:<22} [P={p_winner:.3f}]{upset_flag}"
                )

    champ = df[df["Round"] == "NCG"]["Winner"].values[0]
    champ_seed = df[df["Round"] == "NCG"]["Winner seed"].values[0]
    print(f"\n{'=' * 65}")
    print(f"  PREDICTED CHAMPION: ({int(champ_seed)}) {champ}")
    print(f"{'=' * 65}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading and training on 2008–2025 data...")
    train_df = load_training_data()
    models = train_models(train_df)
    bart = load_bart_2026()

    all_results = []
    region_champs = {}

    for region, games in R64_BRACKET.items():
        region_results, champ_name, champ_seed = simulate_region(
            region, games, bart, models
        )
        all_results.extend(region_results)
        region_champs[region] = (champ_name, champ_seed)

    all_results.extend(simulate_final_four(region_champs, bart, models))

    display_results(all_results)


if __name__ == "__main__":
    main()
