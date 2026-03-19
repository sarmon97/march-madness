"""
Scrapes NCAA tournament first-round (Round of 64) results from Sports Reference.

"First round" is defined strictly as Round of 64 matchups (seed pairs 1v16, 2v15,
3v14, 4v13, 5v12, 6v11, 7v10, 8v9). First Four play-in games are excluded because
they are same-seed matchups and not predictive-model targets.

Score is split into Score 1 and Score 2 rather than a combined string (e.g. "75-68")
because arithmetic on a string is not useful — margin of victory is immediately
computable from two integer columns.

Team 1 is always the higher seed (lower seed number).

Usage (CLI):
    python scrapers/tournament_results.py --start 1985 --end 2025
    python scrapers/tournament_results.py --start 1985 --end 2025 --output data/tournament_results.csv

Usage (Python):
    from scrapers.tournament_results import get_tournament_results
    df = get_tournament_results()

Requirements:
    pip install requests beautifulsoup4 pandas
"""

import time
import argparse

import requests
from bs4 import BeautifulSoup
import pandas as pd


# Sports Reference changed their URL structure at some point to include "men/".
# We try the newer format first and fall back to the older one.
URL_TEMPLATES = [
    "https://www.sports-reference.com/cbb/postseason/men/{year}-ncaa.html",
    "https://www.sports-reference.com/cbb/postseason/{year}-ncaa.html",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (research project)"}

# Be respectful of Sports Reference's rate limits.
REQUEST_DELAY_SECONDS = 4

# 2020 tournament was cancelled (COVID-19).
CANCELLED_YEARS = {2020}

# Valid Round of 64 seed matchups. Any game with seeds outside these pairs
# is either a First Four game or a data issue.
ROUND_OF_64_SEED_PAIRS = frozenset([
    frozenset([1, 16]),
    frozenset([2, 15]),
    frozenset([3, 14]),
    frozenset([4, 13]),
    frozenset([5, 12]),
    frozenset([6, 11]),
    frozenset([7, 10]),
    frozenset([8,  9]),
])


def _fetch_page(year: int) -> str:
    for template in URL_TEMPLATES:
        url = template.format(year=year)
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code == 200:
            return resp.text
        if resp.status_code == 404:
            continue
        resp.raise_for_status()
    raise ValueError(f"No tournament page found for {year} at any known URL.")


def _parse_team(div) -> dict | None:
    """Extract seed, name, and score from a team div."""
    spans = div.find_all("span", recursive=False)
    links = div.find_all("a", recursive=False)
    if not spans or len(links) < 2:
        return None
    try:
        seed = int(spans[0].get_text(strip=True))
        name = links[0].get_text(strip=True)
        score = int(links[1].get_text(strip=True))
    except (ValueError, IndexError):
        return None
    return {"name": name, "seed": seed, "score": score}


def _parse_first_round(html: str, year: int) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    games = []

    # Each region is a separate div#bracket. The first div.round within each
    # regional bracket is the Round of 64.
    for bracket in soup.find_all("div", id="bracket"):
        first_round_div = bracket.find("div", class_="round")
        if not first_round_div:
            continue

        # Direct child divs of the round div are individual game containers.
        for game_div in first_round_div.find_all("div", recursive=False):
            team_divs = game_div.find_all("div", recursive=False)
            if len(team_divs) != 2:
                continue

            t1 = _parse_team(team_divs[0])
            t2 = _parse_team(team_divs[1])
            if not t1 or not t2:
                continue

            # Skip First Four games (same-seed or non-standard matchups).
            seed_pair = frozenset([t1["seed"], t2["seed"]])
            if seed_pair not in ROUND_OF_64_SEED_PAIRS:
                continue

            # Team 1 is always the higher seed (lower seed number).
            if t1["seed"] > t2["seed"]:
                t1, t2 = t2, t1

            games.append({
                "Team 1":  t1["name"],
                "Seed 1":  t1["seed"],
                "Score 1": t1["score"],
                "Team 2":  t2["name"],
                "Seed 2":  t2["seed"],
                "Score 2": t2["score"],
                "Year":    year,
            })

    return games


def get_tournament_results(start_year: int = 1985, end_year: int = 2025) -> pd.DataFrame:
    """
    Scrape NCAA tournament Round of 64 results for a range of years.

    Args:
        start_year: First year to scrape (inclusive). Default 1985 (first 64-team field).
        end_year:   Last year to scrape (inclusive). Default 2025.

    Returns:
        DataFrame with columns:
            Team 1   (str)  — higher seed
            Seed 1   (int)
            Score 1  (int)  — Team 1's final score
            Team 2   (str)  — lower seed
            Seed 2   (int)
            Score 2  (int)  — Team 2's final score
            Year     (int)
    """
    years = [y for y in range(start_year, end_year + 1) if y not in CANCELLED_YEARS]
    all_games: list[dict] = []

    for i, year in enumerate(years):
        print(f"[{i+1}/{len(years)}] Fetching {year}...", end=" ", flush=True)
        try:
            html = _fetch_page(year)
            games = _parse_first_round(html, year)
            all_games.extend(games)
            print(f"{len(games)} games")
        except Exception as e:
            print(f"FAILED — {e}")

        if i < len(years) - 1:
            time.sleep(REQUEST_DELAY_SECONDS)

    if not all_games:
        raise RuntimeError("No games were scraped. Check network access and URL formats.")

    df = pd.DataFrame(all_games, columns=[
        "Team 1", "Seed 1", "Score 1",
        "Team 2", "Seed 2", "Score 2",
        "Year",
    ])
    print(f"\nTotal games scraped: {len(df)} across {df['Year'].nunique()} tournaments.")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape NCAA tournament Round of 64 results.")
    parser.add_argument("--start", type=int, default=1985, help="First year (default 1985)")
    parser.add_argument("--end",   type=int, default=2025, help="Last year (default 2025)")
    parser.add_argument("--output", default=None, help="Optional CSV output path")
    args = parser.parse_args()

    df = get_tournament_results(start_year=args.start, end_year=args.end)
    print(df.head(10).to_string(index=False))

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")
