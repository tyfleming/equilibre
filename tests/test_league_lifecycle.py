import random

import pytest

from generals_env.league import LeagueManager


def make_league(tmp_path):
    league = LeagueManager(str(tmp_path / "league.json"))
    league.register_agent("MainAgent", "main")
    league.register_agent(
        "MainExploiter", "main_exploiter", parent="MainAgent"
    )
    league.register_agent(
        "LeagueExploiter", "league_exploiter", parent="MainAgent"
    )
    return league


def test_directional_payoff_matrix_is_symmetric(tmp_path):
    league = make_league(tmp_path)
    league.record_payoff("MainAgent", "MainExploiter", 0.75)

    assert league.get_win_rate("MainAgent", "MainExploiter") == 0.75
    assert league.get_win_rate("MainExploiter", "MainAgent") == 0.25


def test_pfsp_prioritizes_opponents_the_player_does_not_beat(tmp_path):
    league = make_league(tmp_path)
    for _ in range(20):
        league.record_payoff("MainAgent", "Easy", 0.9)
        league.record_payoff("MainAgent", "Hard", 0.1)

    rng = random.Random(7)
    samples = [
        league.sample_pfsp("MainAgent", ["Easy", "Hard"], rng)
        for _ in range(500)
    ]
    assert samples.count("Hard") > 450


def test_retirement_requires_games_or_max_age(tmp_path):
    league = make_league(tmp_path)
    for _ in range(3):
        league.record_payoff("MainExploiter", "MainAgent", 1.0)

    decision, _ = league.retirement_decision(
        "MainExploiter", ["MainAgent"], 0.7, 4, 3, 100
    )
    assert not decision

    league.record_payoff("MainExploiter", "MainAgent", 1.0)
    decision, reason = league.retirement_decision(
        "MainExploiter", ["MainAgent"], 0.7, 4, 4, 100
    )
    assert decision
    assert "win_rate" in reason

    decision, reason = league.retirement_decision(
        "LeagueExploiter", ["MainAgent"], 1.0, 100, 10, 10
    )
    assert decision
    assert reason == "max_age=10"


def test_retirement_archives_payoffs_and_resets_generation(tmp_path):
    league = make_league(tmp_path)
    league.record_payoff("MainExploiter", "MainAgent", 1.0)
    league.stats["elos"]["MainAgent"] = 1200.0
    league.stats["elos"]["MainExploiter"] = 1300.0

    league.retire_agent(
        "MainExploiter", "MainExploiter_v0_50", 50, "unit-test"
    )

    assert league.stats["agents"]["MainExploiter"]["generation"] == 1
    assert league.stats["agents"]["MainExploiter"]["last_reset_step"] == 50
    assert league.get_win_rate("MainExploiter_v0_50", "MainAgent") == 1.0
    assert league.get_win_rate("MainExploiter", "MainAgent") == 0.5
    assert league.get_elo("MainExploiter_v0_50") == 1300.0
    assert league.get_elo("MainExploiter") == 1200.0

    restored = LeagueManager(league.stats_path)
    assert restored.stats["lifecycle_events"][-1]["snapshot"] == (
        "MainExploiter_v0_50"
    )
    event = restored.stats["lifecycle_events"][-1]
    assert event["retired_elo"] == 1300.0
    assert event["age_steps"] == 50
    assert event["evaluated_games"] == 1


def test_structured_metrics_exposure_and_seat_diagnostics(tmp_path):
    league = make_league(tmp_path)
    league.log_training_step(
        3, 1.0, 2.0, 3.0, 0.1, 0.2, 0.3,
        metrics={"MainAgent": {"grad_norm": 0.5}},
        opponents={"MainAgent": "snapshot_1"},
        generations={"MainAgent": 2},
    )
    league.log_match("MainAgent", "snapshot_1", 0, 12, 20, 10)
    entry = league.stats["training_logs"][-1]
    assert entry["metrics"]["MainAgent"]["grad_norm"] == 0.5
    assert league.stats["opponent_exposure"]["MainAgent"]["snapshot_1"] == 1
    assert league.stats["seat_results"]["player0_wins"] == 1
    assert league.stats["seat_results"]["total_turns"] == 12


def test_cross_population_evaluation_schedule(tmp_path):
    league = make_league(tmp_path)
    active = ["MainAgent", "MainExploiter", "LeagueExploiter"]
    historical = [f"snapshot_{i}" for i in range(5)]
    schedule = league.build_evaluation_schedule(
        active, historical, random.Random(3), max_historical=2
    )

    active_pairs = [pair for pair in schedule if pair[1] in active]
    historical_pairs = [pair for pair in schedule if pair[1] not in active]
    assert len(active_pairs) == 3
    assert len(historical_pairs) == 6
    assert len(set(schedule)) == len(schedule)


def test_empty_pfsp_population_is_rejected(tmp_path):
    league = make_league(tmp_path)
    with pytest.raises(ValueError, match="at least one opponent"):
        league.sample_pfsp("MainAgent", [], random.Random(0))
