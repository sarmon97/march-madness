# March Madness

Analyzes NCAA Men's Basketball Tournament Round of 64 results using historical data and team efficiency metrics.

## Goals

- Scrape and clean historical Round of 64 results (1985–present)
- Fetch team efficiency metrics (Barttorvik, 2008–present)
- Identify which efficiency features best separate winners from losers
- Build models to predict game outcomes

## Project Structure

```
march-madness/
├── scrapers/
│   ├── tournament_results.py       # Scrapes Round of 64 results from Sports Reference (1985–2025)
│   ├── all_tournament_results.py   # Scrapes all-round results from Sports Reference (2008–2025)
│   └── barttorvik_scraper.py       # Fetches team efficiency metrics from Barttorvik (2008–2025)
├── analysis/
│   └── feature_analysis.py     # Ranks Barttorvik features by how well they separate winners from losers
├── tests/
│   └── test_tournament_results.py
├── data/                        # Output CSVs (gitignored)
├── requirements.txt
└── .gitignore
```

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Scrape historical tournament results

**From the command line:**
```bash
python scrapers/tournament_results.py --start 1985 --end 2025 --output data/tournament_results.csv
```

**From Python:**
```python
from scrapers.tournament_results import get_tournament_results

df = get_tournament_results(start_year=1985, end_year=2025)
```

The resulting DataFrame has columns: `Team 1`, `Seed 1`, `Score 1`, `Team 2`, `Seed 2`, `Score 2`, `Year`.
`Team 1` is always the higher seed (lower seed number). `Score 1` / `Score 2` are integers.

**Fetch Barttorvik efficiency metrics (2008–2025):**
```bash
python scrapers/barttorvik_scraper.py --start 2008 --end 2025 --output data/barttorvik_stats.csv
```
Columns: `Rk`, `Team`, `Conf`, `G`, `Rec`, `AdjOE`, `AdjDE`, `Barthag`, `EFG%`, `EFGD%`, `TOR`, `TORD`, `ORB`, `DRB`, `FTR`, `FTRD`, `2P%`, `2P%D`, `3P%`, `3P%D`, `3PR`, `3PRD`, `Tempo`, `WAB`, `Year`. Team names are normalized to match Sports Reference conventions.

**Fetch all-round tournament results (2008–2025):**
```bash
python scrapers/all_tournament_results.py --start 2008 --end 2025 --output data/all_tournament_results.csv
```
Columns: `Team 1`, `Seed 1`, `Score 1`, `Team 2`, `Seed 2`, `Score 2`, `Round`, `Year`. Rounds: R64, R32, S16, E8, F4, NCG. First Four play-in games excluded.

### 3. Analyze feature importance

```bash
python analysis/feature_analysis.py
```

Joins tournament results with Barttorvik data and computes `X_del = winner_X - loser_X` for each efficiency feature across all Round of 64 games. Reports mean and effect size (mean / std) for each feature, ranked by absolute effect size. Features like `Barthag`, `WAB`, `AdjDE`, and `AdjOE` show the strongest separation between winners and losers.

### 4. Run tests

```bash
python3 -m pytest tests/ -v
```

## Notes

- **"First round"** is defined as the Round of 64 only. First Four play-in games are excluded.
- **2020** is skipped — the tournament was cancelled due to COVID-19.
- Data is sourced from [Sports Reference CBB](https://www.sports-reference.com/cbb/). The scraper adds a 4-second delay between requests to respect their rate limits.
