"""
Scrapes all team stats from Barttorvik (T-Rank) for a range of years.

Uses Playwright to render trank.php, since the four factors (EFG%, TOR, etc.)
are only available in the rendered HTML — they are not present in the JSON API.

Columns returned (matching Barttorvik's display columns):
    Rk       — T-Rank
    Team     — normalized to Sports Reference naming (see EXPLICIT_MAP)
    Conf     — conference
    G        — games played
    Rec      — W-L record string
    AdjOE    — Adjusted Offensive Efficiency (pts per 100 possessions)
    AdjDE    — Adjusted Defensive Efficiency (lower is better)
    Barthag  — probability of beating an average D1 opponent (0–1)
    EFG%     — effective field goal percentage (offensive)
    EFGD%    — effective field goal percentage allowed (defensive)
    TOR      — turnover rate (offensive)
    TORD     — opponent turnover rate (defensive)
    ORB      — offensive rebound rate
    DRB      — opponent offensive rebound rate
    FTR      — free throw rate (FTA/FGA, offensive)
    FTRD     — opponent free throw rate (defensive)
    2P%      — two-point field goal percentage (offensive)
    2P%D     — opponent two-point field goal percentage (defensive)
    3P%      — three-point field goal percentage (offensive)
    3P%D     — opponent three-point field goal percentage (defensive)
    3PR      — three-point attempt rate (% of FGA that are 3s, offensive)
    3PRD     — opponent three-point attempt rate (defensive)
    Tempo    — adjusted possessions per 40 minutes
    WAB      — Wins Above Bubble
    Year     — season year

Stat columns with embedded ranks (e.g. AdjOE displayed as "124.7\n11") are
stripped to just the numeric value. Percentages are stored as displayed
(e.g. EFG% = 51.7, not 0.517).

Usage (CLI):
    python scrapers/barttorvik_scraper.py --start 2008 --end 2025 --output data/barttorvik_stats.csv

Usage (Python):
    from scrapers.barttorvik_scraper import get_barttorvik_stats
    df = get_barttorvik_stats(start_year=2008, end_year=2025)

Requirements:
    pip install playwright pandas
    playwright install chromium
"""

import asyncio
import argparse

import pandas as pd
from playwright.async_api import async_playwright


PAGE_URL = "https://barttorvik.com/trank.php?year={year}#"
PAGE_LOAD_TIMEOUT = 30_000
REQUEST_DELAY_SECONDS = 3

BARTTORVIK_YEAR_MIN = 2008
BARTTORVIK_YEAR_MAX = 2025

# Display column names in the order they appear in the rendered table.
COLUMNS = [
    "Rk", "Team", "Conf", "G", "Rec",
    "AdjOE", "AdjDE", "Barthag",
    "EFG%", "EFGD%", "TOR", "TORD", "ORB", "DRB", "FTR", "FTRD",
    "2P%", "2P%D", "3P%", "3P%D", "3PR", "3PRD",
    "Tempo", "WAB",
]

# Numeric columns (everything except string/identifier columns).
NUMERIC_COLS = [c for c in COLUMNS if c not in ("Team", "Conf", "Rec")]

# ---------------------------------------------------------------------------
# Name normalization: Barttorvik name → Sports Reference name
#
# Two-layer approach:
#   1. Explicit overrides for names that don't follow any systematic rule.
#   2. Systematic rules applied after explicit overrides:
#        - "X St."      → "X State"   (e.g. "Iowa St." → "Iowa State")
#        - "Cal St. X"  → "Cal State X"
#
# Extend EXPLICIT_MAP whenever a new mismatch is found during the merge step.
# ---------------------------------------------------------------------------
EXPLICIT_MAP: dict[str, str] = {
    # Barttorvik full name → Sports Reference abbreviation
    "Connecticut":              "UConn",
    "North Carolina":           "UNC",
    "Mississippi":              "Ole Miss",
    "Pittsburgh":               "Pitt",
    "N.C. State":               "NC State",
    "East Tennessee St.":       "ETSU",
    "Loyola Chicago":           "Loyola (IL)",
    "Albany":                   "Albany (NY)",
    "Charleston":               "College of Charleston",
    "Gardner Webb":             "Gardner-Webb",
    "Arkansas Pine Bluff":      "Arkansas-Pine Bluff",
    "St. John's":               "St. John's (NY)",
    "Texas A&M Corpus Chris":   "Texas A&M-Corpus Christi",
    "SIU Edwardsville":         "SIU-Edwardsville",
    # Barttorvik adds "St." but Sports Reference drops it entirely
    "McNeese St.":              "McNeese",
    "Grambling St.":            "Grambling",
    "Sam Houston St.":          "Sam Houston",
    # Barttorvik uses full names; Sports Reference uses abbreviations
    "Louisiana State":          "LSU",
    "Southern California":      "USC",
    "Massachusetts":            "UMass",
    "Nevada Las Vegas":         "UNLV",
    "Virginia Commonwealth":    "VCU",
    "Central Florida":          "UCF",
    "Alabama Birmingham":       "UAB",
    "Texas El Paso":            "UTEP",
    "Maryland Baltimore County": "UMBC",
    "Long Island University":   "LIU",
    "Illinois Chicago":         "UIC",
    "Nebraska Omaha":           "Omaha",
    "Fairleigh Dickinson":      "FDU",
    "IU Indy":                  "IU Indianapolis",
    "Detroit":                  "Detroit Mercy",
    # Parenthetical formats
    "Miami FL":                 "Miami (FL)",
    "Miami OH":                 "Miami (OH)",
    "Saint Francis PA":         "Saint Francis (PA)",
    "Loyola MD":                "Loyola (MD)",
    # Hyphen differences
    "Arkansas Little Rock":     "Little Rock",
    "Texas San Antonio":        "UTSA",
    "Texas Arlington":          "UT Arlington",
    # UNC variants
    "NC Asheville":             "UNC Asheville",
    "NC Greensboro":            "UNC Greensboro",
    "NC Wilmington":            "UNC Wilmington",
}


def _normalize_name(name: str) -> str:
    """Normalize a Barttorvik team name to its Sports Reference equivalent."""
    if name in EXPLICIT_MAP:
        return EXPLICIT_MAP[name]
    if name.startswith("Cal St. "):
        return "Cal State " + name[8:]
    if name.endswith(" St."):
        return name[:-4] + " State"
    return name


def _parse_cell(col: str, raw: str) -> str | float | int | None:
    """
    Parse a single table cell value.
    Cells with embedded ranks look like "124.7\n11" — take only the first part.
    Team cells may have seed info appended: "Houston\n   1 seed, Finals".
    """
    val = raw.split("\n")[0].strip()
    if not val or val == "-":
        return None
    if col in NUMERIC_COLS:
        try:
            return float(val.replace("+", ""))
        except ValueError:
            return None
    return val


async def _scrape_year(page, year: int) -> list[dict]:
    url = PAGE_URL.format(year=year)
    await page.goto(url, wait_until="networkidle", timeout=PAGE_LOAD_TIMEOUT)

    raw_rows = await page.evaluate("""
        () => {
            const rows = [];
            document.querySelectorAll('tbody tr').forEach(tr => {
                const cells = Array.from(tr.querySelectorAll('td'));
                if (cells.length >= 24)
                    rows.push(cells.map(td => td.innerText));
            });
            return rows;
        }
    """)

    records = []
    for raw_row in raw_rows:
        record = {"Year": year}
        for col, raw_val in zip(COLUMNS, raw_row):
            record[col] = _parse_cell(col, raw_val)
        # Normalize team name
        if record.get("Team"):
            record["Team"] = _normalize_name(record["Team"])
        records.append(record)

    return records


async def _scrape_all(start_year: int, end_year: int) -> pd.DataFrame:
    years = list(range(start_year, end_year + 1))
    all_records: list[dict] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/120.0.0.0 Safari/537.36"
        )
        page = await context.new_page()

        for i, year in enumerate(years):
            print(f"[{i+1}/{len(years)}] Fetching {year}...", end=" ", flush=True)
            try:
                records = await _scrape_year(page, year)
                all_records.extend(records)
                print(f"{len(records)} teams")
            except Exception as e:
                print(f"FAILED — {e}")

            if i < len(years) - 1:
                await asyncio.sleep(REQUEST_DELAY_SECONDS)

        await browser.close()

    if not all_records:
        raise RuntimeError("No data was fetched. Check network access and Playwright setup.")

    col_order = COLUMNS + ["Year"]
    df = pd.DataFrame(all_records, columns=col_order)
    print(f"\nTotal records: {len(df)} across {df['Year'].nunique()} seasons.")
    return df


def get_barttorvik_stats(start_year: int = 2008, end_year: int = 2025) -> pd.DataFrame:
    """
    Scrape all Barttorvik team stats for a range of years.

    Args:
        start_year: First year to fetch (inclusive). Minimum: 2008.
        end_year:   Last year to fetch (inclusive).

    Returns:
        DataFrame with columns: Rk, Team, Conf, G, Rec, AdjOE, AdjDE, Barthag,
        EFG%, EFGD%, TOR, TORD, ORB, DRB, FTR, FTRD, 2P%, 2P%D, 3P%, 3P%D,
        3PR, 3PRD, Tempo, WAB, Year
    """
    if start_year < BARTTORVIK_YEAR_MIN:
        raise ValueError(
            f"Barttorvik data is only available from {BARTTORVIK_YEAR_MIN}. "
            f"Requested start year: {start_year}."
        )
    return asyncio.run(_scrape_all(start_year, end_year))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape all Barttorvik team stats.")
    parser.add_argument("--start", type=int, default=2008, help="First year (default 2008)")
    parser.add_argument("--end",   type=int, default=2025, help="Last year (default 2025)")
    parser.add_argument("--output", default=None, help="Optional CSV output path")
    args = parser.parse_args()

    df = get_barttorvik_stats(start_year=args.start, end_year=args.end)
    print(df.head(5).to_string(index=False))

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")
