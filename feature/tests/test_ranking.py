import pytest

from ranking import Candidate, ScoringConfig, Weights, analyze, rank_candidates
from ranking.sample_data import SAMPLE_CANDIDATES


def test_weights_normalise_from_percentages():
    w = Weights(cost=45, performance=35, stock=20).normalized()
    assert w.cost == pytest.approx(0.45)
    assert w.performance == pytest.approx(0.35)
    assert w.stock == pytest.approx(0.20)


def test_all_zero_weights_rejected():
    with pytest.raises(ValueError):
        Weights(cost=0, performance=0, stock=0)


def test_default_ranking_order():
    ranking = rank_candidates(SAMPLE_CANDIDATES)
    assert ranking[0].part == "BS170"
    assert ranking[-1].part == "VN10LP"
    assert [r.rank for r in ranking] == [1, 2, 3, 4]


def test_stale_quote_is_flagged():
    ranking = {r.part: r for r in rank_candidates(SAMPLE_CANDIDATES)}
    assert ranking["ZVN3306A"].stale is True
    assert ranking["BS170"].stale is False


def test_stale_penalty_lowers_score():
    base = {r.part: r.total_score for r in rank_candidates(SAMPLE_CANDIDATES)}
    pen = {r.part: r.total_score for r in rank_candidates(SAMPLE_CANDIDATES, scoring=ScoringConfig(stale_penalty=0.5))}
    assert pen["ZVN3306A"] == pytest.approx(base["ZVN3306A"] * 0.5, abs=0.01)
    assert pen["BS170"] == base["BS170"]


def test_cost_only_weights_pick_cheapest():
    ranking = rank_candidates(SAMPLE_CANDIDATES, Weights(cost=1, performance=0, stock=0))
    assert ranking[0].part == "BS170"


def test_performance_only_weights_pick_lowest_rds():
    ranking = rank_candidates(SAMPLE_CANDIDATES, Weights(cost=0, performance=1, stock=0))
    assert ranking[0].part == "ZVN4206A"


def test_duplicate_part_names_rejected():
    dup = [Candidate(part="A", price_usd=1), Candidate(part="a", price_usd=2)]
    with pytest.raises(ValueError):
        rank_candidates(dup)


def test_missing_performance_gets_neutral_score_and_flag():
    cands = [Candidate(part="A", price_usd=1, rds_on_ohm=2), Candidate(part="B", price_usd=1)]
    ranking = {r.part: r for r in rank_candidates(cands)}
    assert ranking["B"].performance_score == 0.5
    assert "no on-resistance data" in ranking["B"].flags


def test_sensitivity_basic_and_deterministic():
    a = analyze(SAMPLE_CANDIDATES, Weights(), seed=7)
    b = analyze(SAMPLE_CANDIDATES, Weights(), seed=7)
    assert a.baseline_winner == "BS170"
    assert a.pure_criterion_winners["performance"] == "ZVN4206A"
    assert a.pure_criterion_winners["cost"] == "BS170"
    assert 0 < a.baseline_winner_grid_share <= 1
    assert a.baseline_winner_mc_share == b.baseline_winner_mc_share
    assert a.grid_points == 231  # 20 divisions -> (21*22)/2
    assert abs(sum(s.win_share for s in a.part_stats) - 1) < 0.01
    assert a.robustness in {"robust", "moderate", "sensitive"}


def test_sensitivity_finds_performance_breakpoint():
    r = analyze(SAMPLE_CANDIDATES, Weights())
    perf = [b for b in r.breakpoints if b.criterion == "performance"]
    assert perf and perf[0].from_part == "BS170" and perf[0].to_part == "ZVN4206A"
    assert r.nearest_flip is not None and r.nearest_flip.winner == "ZVN4206A"


def test_sensitivity_needs_two_candidates():
    with pytest.raises(ValueError):
        analyze([Candidate(part="A", price_usd=1)], Weights())


def test_zero_weight_stays_zero_in_monte_carlo():
    r = analyze(SAMPLE_CANDIDATES, Weights(cost=1, performance=0, stock=0), mc_samples=200)
    assert r.baseline_winner_mc_share == 1.0