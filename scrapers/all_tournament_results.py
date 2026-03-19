"""
Scrapes all NCAA tournament game results (every round) from Sports Reference
for a range of years.

Rounds included: R64, R32, S16, E8, F4, NCG.
First Four play-in games (same-seed matchups) are excluded.
Placeholder round divs (no score yet) are skipped automatically.

Output columns:
    Team 1   (str)  — higher seed (lower seed number)
    Seed 1   (int)
    Score 1  (int)
    Team 2   (str)  — lower seed
    Seed 2   (int)
    Score 2  (int)
    Round    (str)  — R64, R32, S16, E8, F4, NCG
    Year     (int)

Usage (CLI):
    python scrapers/all_tournament_results.py --start 2008 --end 2025 --output data/all_tournament_results.csv

Usage (Python):
    from scrapers.all_tournament_results import get_all_tournament_results
    df = get_all_tournament_results(start_year=2008, end_year=2025)

Requirements:
    pip install requests beautifulsoup4 pandas
"""

import argparse
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup


URL_TEMPLATES = [
    "https://www.sports-reference.com/cbb/postseason/men/{year}-ncaa.html",
    "https://www.sports-reference.com/cbb/postseason/{year}-ncaa.html",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (research project)"}
REQUEST_DELAY_SECONDS = 4
CANCELLED_YEARS = {2020}

# Round label by (is_national_bracket, round_index).
# Regional brackets (index 0–3) have 4 real rounds then a placeholder.
# National bracket (last bracket) has 2 real rounds then a placeholder.
ROUND_LABELS: dict[tuple[bool, int], str] = {
    (False, 0): "R64",
    (False, 1): "R32",
    (False, 2): "S16",
    (False, 3): "E8",
    (True,  0): "F4",
    (True,  1): "NCG",
}


def _fetch_page(year: int) -> str:
    for template in URL_TEMPLATES:
        url = template.format(year=year)
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code == 200:
            return resp.text
        if resp.status_code == 404:
            continue
        resp.raise_for_status()
    raise ValueError(f"No tournament page found for {year}.")


def _parse_team(div) -> dict | None:
    """Extract seed, name, and score from a team div. Returns None if incomplete."""
    spans = div.find_all("span", recursive=False)
    links = div.find_all("a", recursive=False)
    if not spans or len(links) < 2:
        return None
    try:
        seed  = int(spans[0].get_text(strip=True))
        name  = links[0].get_text(strip=True)
        score = int(links[1].get_text(strip=True))
    except (ValueError, IndexError):
        return None
    return {"name": name, "seed": seed, "score": score}


def _parse_all_rounds(html: str, year: int) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    brackets = soup.find_all("div", id="bracket")
    games = []

    for b_idx, bracket in enumerate(brackets):
        is_national = b_idx == len(brackets) - 1
        round_divs = bracket.find_all("div", class_="round")

        for r_idx, round_div in enumerate(round_divs):
            label = ROUND_LABELS.get((is_national, r_idx))
            if label is None:
                continue  # placeholder round

            for game_div in round_div.find_all("div", recursive=False):
                team_divs = game_div.find_all("div", recursive=False)
                if len(team_divs) != 2:
                    continue

                t1 = _parse_team(team_divs[0])
                t2 = _parse_team(team_divs[1])
                if not t1 or not t2:
                    continue  # incomplete (no score yet, or malformed)

                # Skip First Four play-in games (same-seed matchups in R64 only)
                if label == "R64" and t1["seed"] == t2["seed"]:
                    continue

                # Team 1 is always the higher seed (lower seed number)
                if t1["seed"] > t2["seed"]:
                    t1, t2 = t2, t1

                games.append({
                    "Team 1":  t1["name"],
                    "Seed 1":  t1["seed"],
                    "Score 1": t1["score"],
                    "Team 2":  t2["name"],
                    "Seed 2":  t2["seed"],
                    "Score 2": t2["score"],
                    "Round":   label,
                    "Year":    year,
                })

    return games


def get_all_tournament_results(start_year: int = 2008, end_year: int = 2025) -> pd.DataFrame:
    """
    Scrape all NCAA tournament game results for a range of years.

    Args:
        start_year: First year to scrape (inclusive). Default 2008 (start of Barttorvik data).
        end_year:   Last year to scrape (inclusive). Default 2025.

    Returns:
        DataFrame with columns: Team 1, Seed 1, Score 1, Team 2, Seed 2, Score 2, Round, Year.
        Team 1 is always the higher seed (lower seed number).
    """
    years = [y for y in range(start_year, end_year + 1) if y not in CANCELLED_YEARS]
    all_games: list[dict] = []

    for i, year in enumerate(years):
        print(f"[{i+1}/{len(years)}] Fetching {year}...", end=" ", flush=True)
        try:
            html = _fetch_page(year)
            games = _parse_all_rounds(html, year)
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
        "Round", "Year",
    ])
    print(f"\nTotal games scraped: {len(df)} across {df['Year'].nunique()} tournaments.")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape all NCAA tournament game results.")
    parser.add_argument("--start", type=int, default=2008, help="First year (default 2008)")
    parser.add_argument("--end",   type=int, default=2025, help="Last year (default 2025)")
    parser.add_argument("--output", default=None, help="Optional CSV output path")
    args = parser.parse_args()

    df = get_all_tournament_results(start_year=args.start, end_year=args.end)
    print(df.head(10).to_string(index=False))

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")
