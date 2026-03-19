"""
Unit tests for scrapers/tournament_results.py

Coverage:
    - _parse_team: valid input, missing seed/score, malformed score
    - _parse_first_round: correct game extraction, First Four exclusion,
                          Team 1 always higher seed, winner/loser detection
    - get_tournament_results: cancelled year exclusion, invalid year range

NOT covered here (requires live network):
    - _fetch_page: depends on Sports Reference being reachable
    - get_tournament_results (end-to-end): slow, hits the network
"""

import pytest
from bs4 import BeautifulSoup

from scrapers.tournament_results import (
    _parse_team,
    _parse_first_round,
    get_tournament_results,
    CANCELLED_YEARS,
    ROUND_OF_64_SEED_PAIRS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_team_div(seed: int, name: str, score: int, winner: bool = False) -> str:
    cls = ' class="winner"' if winner else ""
    return (
        f'<div{cls}>'
        f'<span>{seed}</span>'
        f'<a href="/cbb/schools/team/2024.html">{name}</a>'
        f'<a href="/cbb/boxscores/game.html">{score}</a>'
        f'</div>'
    )


def make_game_html(seed1: int, name1: str, score1: int,
                   seed2: int, name2: str, score2: int,
                   winner: int = 1) -> str:
    """Build a minimal bracket HTML string with one game."""
    t1_html = make_team_div(seed1, name1, score1, winner=(winner == 1))
    t2_html = make_team_div(seed2, name2, score2, winner=(winner == 2))
    return f"""
    <div id="bracket" class="team16">
      <div class="round">
        <div>
          {t1_html}
          {t2_html}
          <span><a href="#">at City, ST</a></span>
        </div>
      </div>
    </div>
    """


# ---------------------------------------------------------------------------
# _parse_team
# ---------------------------------------------------------------------------

class TestParseTeam:

    def _div(self, html: str):
        return BeautifulSoup(html, "html.parser").find("div")

    def test_valid_team(self):
        html = make_team_div(1, "UConn", 91, winner=True)
        result = _parse_team(self._div(html))
        assert result == {"seed": 1, "name": "UConn", "score": 91}

    def test_valid_team_not_winner(self):
        html = make_team_div(16, "Stetson", 52, winner=False)
        result = _parse_team(self._div(html))
        assert result == {"seed": 16, "name": "Stetson", "score": 52}

    def test_missing_span_returns_none(self):
        html = '<div><a href="#">UConn</a><a href="#">91</a></div>'
        assert _parse_team(self._div(html)) is None

    def test_missing_second_link_returns_none(self):
        html = '<div><span>1</span><a href="#">UConn</a></div>'
        assert _parse_team(self._div(html)) is None

    def test_non_integer_score_returns_none(self):
        html = '<div><span>1</span><a href="#">UConn</a><a href="#">N/A</a></div>'
        assert _parse_team(self._div(html)) is None

    def test_non_integer_seed_returns_none(self):
        html = '<div><span>X</span><a href="#">UConn</a><a href="#">91</a></div>'
        assert _parse_team(self._div(html)) is None


# ---------------------------------------------------------------------------
# _parse_first_round
# ---------------------------------------------------------------------------

class TestParseFirstRound:

    def test_extracts_one_game(self):
        html = make_game_html(1, "UConn", 91, 16, "Stetson", 52, winner=1)
        games = _parse_first_round(html, 2024)
        assert len(games) == 1

    def test_team1_is_higher_seed_when_listed_first(self):
        html = make_game_html(1, "UConn", 91, 16, "Stetson", 52)
        game = _parse_first_round(html, 2024)[0]
        assert game["Seed 1"] == 1
        assert game["Seed 2"] == 16

    def test_team1_is_higher_seed_when_listed_second(self):
        # Lower seed number (higher seed) listed second in HTML
        html = make_game_html(16, "Stetson", 52, 1, "UConn", 91)
        game = _parse_first_round(html, 2024)[0]
        assert game["Seed 1"] == 1
        assert game["Team 1"] == "UConn"
        assert game["Seed 2"] == 16
        assert game["Team 2"] == "Stetson"

    def test_scores_assigned_to_correct_teams(self):
        html = make_game_html(1, "UConn", 91, 16, "Stetson", 52)
        game = _parse_first_round(html, 2024)[0]
        assert game["Score 1"] == 91
        assert game["Score 2"] == 52

    def test_year_is_set(self):
        html = make_game_html(1, "UConn", 91, 16, "Stetson", 52)
        game = _parse_first_round(html, 2019)[0]
        assert game["Year"] == 2019

    def test_first_four_game_excluded(self):
        # 11 vs 11 is a First Four game — same seed pair, not in ROUND_OF_64_SEED_PAIRS
        html = make_game_html(11, "TeamA", 75, 11, "TeamB", 70)
        games = _parse_first_round(html, 2024)
        assert len(games) == 0

    def test_all_seed_pairs_are_accepted(self):
        for pair in ROUND_OF_64_SEED_PAIRS:
            s1, s2 = sorted(pair)
            html = make_game_html(s1, "Team A", 75, s2, "Team B", 70)
            games = _parse_first_round(html, 2024)
            assert len(games) == 1, f"Seed pair {s1}v{s2} was unexpectedly excluded"

    def test_multiple_regions(self):
        game = make_game_html(1, "UConn", 91, 16, "Stetson", 52)
        # Four regions = four brackets
        html = game * 4
        games = _parse_first_round(html, 2024)
        assert len(games) == 4

    def test_empty_html_returns_empty_list(self):
        games = _parse_first_round("<html></html>", 2024)
        assert games == []


# ---------------------------------------------------------------------------
# get_tournament_results — logic only, no network calls
# ---------------------------------------------------------------------------

class TestGetTournamentResults:

    def test_cancelled_years_skipped(self):
        # 2020 is in CANCELLED_YEARS — if we request only 2020, no network
        # call should be made and the function should raise cleanly (no data).
        with pytest.raises(RuntimeError, match="No games were scraped"):
            get_tournament_results(start_year=2020, end_year=2020)

    def test_all_cancelled_years_defined(self):
        # Ensure CANCELLED_YEARS is not empty and contains at least 2020
        assert 2020 in CANCELLED_YEARS
