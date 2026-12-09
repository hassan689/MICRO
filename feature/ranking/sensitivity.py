import random
from collections import Counter

from .models import (
    Breakpoint, Candidate, NearestFlip, PartRankStats, ScoringConfig,
    SensitivityReport, Sweep, SweepPoint, Weights,
)
from .scoring import Components, combine_total, compute_components, ranked_from_components, rank_order

CRITERIA = ("cost", "performance", "stock")


def _vary(base: tuple[float, float, float], axis: int, t: float) -> tuple[float, float, float]:
    """Set one weight to t and rescale the other two in their baseline proportion."""
    others = [i for i in range(3) if i != axis]
    rest = 1.0 - t
    s = sum(base[i] for i in others)
    w = [0.0, 0.0, 0.0]
    w[axis] = t
    for i in others:
        w[i] = rest * (base[i] / s) if s > 1e-12 else rest / 2
    return (w[0], w[1], w[2])


def _classify(grid_share: float, mc_share: float | None) -> str:
    mc = grid_share if mc_share is None else mc_share
    if grid_share >= 0.80 and mc >= 0.95:
        return "robust"
    if grid_share >= 0.50 or mc >= 0.80:
        return "moderate"
    return "sensitive"


def analyze(
    candidates: list[Candidate],
    weights: Weights,
    scoring: ScoringConfig | None = None,
    grid_divisions: int = 20,
    mc_samples: int = 2000,
    relative_noise: float = 0.25,
    seed: int = 42,
    sweep_step_percent: int = 5,
) -> SensitivityReport:
    if len(candidates) < 2:
        raise ValueError("Sensitivity analysis needs at least two candidates")

    scoring = scoring or ScoringConfig()
    comps: list[Components] = compute_components(candidates, scoring)
    k = len(comps)
    base_w = weights.normalized()
    bw = base_w.as_tuple()

    baseline_ranking = ranked_from_components(comps, bw)
    baseline_winner = baseline_ranking[0].part

    # ---------- 1. Full grid over every weight combination ----------
    n = grid_divisions
    win_counts: Counter[str] = Counter()
    rank_sum = [0] * k
    rank_min = [k] * k
    rank_max = [1] * k
    points = 0
    nearest: tuple[float, tuple[float, float, float], str] | None = None

    for i in range(n + 1):
        for j in range(n + 1 - i):
            w = (i / n, j / n, (n - i - j) / n)
            order = rank_order(comps, w)
            points += 1
            winner = comps[order[0]].part
            win_counts[winner] += 1
            for pos, idx in enumerate(order, 1):
                rank_sum[idx] += pos
                rank_min[idx] = min(rank_min[idx], pos)
                rank_max[idx] = max(rank_max[idx], pos)
            if winner != baseline_winner:
                dist = sum(abs(a - b) for a, b in zip(w, bw))
                if nearest is None or dist < nearest[0]:
                    nearest = (dist, w, winner)

    part_stats = [
        PartRankStats(
            part=c.part,
            win_share=round(win_counts[c.part] / points, 4),
            min_rank=rank_min[i],
            max_rank=rank_max[i],
            mean_rank=round(rank_sum[i] / points, 3),
        )
        for i, c in enumerate(comps)
    ]
    part_stats.sort(key=lambda s: (-s.win_share, s.mean_rank))
    grid_share = round(win_counts[baseline_winner] / points, 4)

    # ---------- 2. Winner if only one criterion counted ----------
    corners = {
        "cost": (1.0, 0.0, 0.0),
        "performance": (0.0, 1.0, 0.0),
        "stock": (0.0, 0.0, 1.0),
    }
    pure = {name: comps[rank_order(comps, w)[0]].part for name, w in corners.items()}

    # ---------- 3. One-at-a-time sweeps and breakpoints ----------
    sweep_values = list(range(0, 101, sweep_step_percent))
    if sweep_values[-1] != 100:
        sweep_values.append(100)

    sweeps: list[Sweep] = []
    breakpoints: list[Breakpoint] = []
    for axis, name in enumerate(CRITERIA):
        pts = []
        for pct in sweep_values:
            w = _vary(bw, axis, pct / 100)
            order = rank_order(comps, w)
            pts.append(SweepPoint(
                weight=pct / 100,
                winner=comps[order[0]].part,
                scores={c.part: round(combine_total(c, *w), 2) for c in comps},
            ))
        sweeps.append(Sweep(criterion=name, points=pts))

        prev = None
        for pct in range(0, 101):  # 1% resolution for the exact crossover
            w = _vary(bw, axis, pct / 100)
            winner = comps[rank_order(comps, w)[0]].part
            if prev is not None and winner != prev:
                breakpoints.append(Breakpoint(
                    criterion=name, at_weight=pct / 100, from_part=prev, to_part=winner
                ))
            prev = winner

    # ---------- 4. Monte Carlo perturbation of the chosen weights ----------
    mc_share: float | None = None
    if mc_samples > 0:
        rng = random.Random(seed)
        same = 0
        for _ in range(mc_samples):
            raw = [b * (1 + rng.uniform(-relative_noise, relative_noise)) for b in bw]
            total = sum(raw)
            w = tuple(x / total for x in raw) if total > 0 else bw
            if comps[rank_order(comps, w)[0]].part == baseline_winner:
                same += 1
        mc_share = round(same / mc_samples, 4)

    robustness = _classify(grid_share, mc_share)

    # ---------- 5. Plain-language summary ----------
    parts = [
        f"{baseline_winner} ranks #1 at the chosen weights "
        f"(cost {bw[0]*100:.0f}%, performance {bw[1]*100:.0f}%, stock {bw[2]*100:.0f}%).",
        f"It stays #1 in {grid_share*100:.0f}% of all {points} tested weight combinations",
    ]
    if mc_share is not None:
        parts[-1] += f" and in {mc_share*100:.0f}% of {mc_samples} random +/-{relative_noise*100:.0f}% weight changes."
    else:
        parts[-1] += "."
    if nearest:
        parts.append(
            f"The nearest weights that change the winner (to {nearest[2]}) need about "
            f"{nearest[0]/2*100:.0f}% of the total weight to move between criteria."
        )
    else:
        parts.append("No weight combination changes the winner.")
    parts.append(f"Verdict: {robustness}.")

    nearest_flip = None
    if nearest:
        nearest_flip = NearestFlip(
            weights=Weights(cost=round(nearest[1][0], 4), performance=round(nearest[1][1], 4), stock=round(nearest[1][2], 4)),
            winner=nearest[2],
            weight_moved=round(nearest[0] / 2, 4),
        )

    return SensitivityReport(
        baseline_weights=Weights(cost=round(bw[0], 4), performance=round(bw[1], 4), stock=round(bw[2], 4)),
        baseline_ranking=baseline_ranking,
        baseline_winner=baseline_winner,
        grid_divisions=n,
        grid_points=points,
        baseline_winner_grid_share=grid_share,
        monte_carlo_samples=mc_samples,
        relative_noise=relative_noise,
        baseline_winner_mc_share=mc_share,
        part_stats=part_stats,
        pure_criterion_winners=pure,
        sweeps=sweeps,
        breakpoints=breakpoints,
        nearest_flip=nearest_flip,
        robustness=robustness,
        summary=" ".join(parts),
    )