from pydantic import BaseModel, Field, model_validator


class Candidate(BaseModel):
    part: str = Field(min_length=1, max_length=100)
    price_usd: float = Field(gt=0)
    rds_on_ohm: float | None = Field(default=None, gt=0)  # performance, lower is better
    stock: int = Field(default=0, ge=0)
    quote_age_days: int | None = Field(default=None, ge=0)
    flags: list[str] = Field(default_factory=list, max_length=20)


class Weights(BaseModel):
    """Any non-negative numbers; they are normalised to sum to 1 (45/35/20 or 0.45/0.35/0.20)."""

    cost: float = Field(default=0.45, ge=0)
    performance: float = Field(default=0.35, ge=0)
    stock: float = Field(default=0.20, ge=0)

    @model_validator(mode="after")
    def _not_all_zero(self):
        if self.cost + self.performance + self.stock <= 0:
            raise ValueError("At least one weight must be greater than zero")
        return self

    def normalized(self) -> "Weights":
        total = self.cost + self.performance + self.stock
        return Weights(
            cost=self.cost / total,
            performance=self.performance / total,
            stock=self.stock / total,
        )

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.cost, self.performance, self.stock)


class ScoringConfig(BaseModel):
    stale_after_days: int = Field(default=30, ge=0)
    # Fraction removed from the total score of a stale quote (0 = only flag it).
    stale_penalty: float = Field(default=0.0, ge=0, le=1)
    # Score (0..1) given to a part that has no on-resistance data.
    missing_performance_score: float = Field(default=0.5, ge=0, le=1)


class RankedPart(BaseModel):
    rank: int
    part: str
    price_usd: float
    total_score: float          # 0..100
    cost_score: float           # 0..1
    performance_score: float    # 0..1
    stock_score: float          # 0..1
    stale: bool
    quote_age_days: int | None
    flags: list[str]
    comment: str


class RankRequest(BaseModel):
    candidates: list[Candidate] = Field(min_length=1, max_length=200)
    weights: Weights = Field(default_factory=Weights)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)


class RankResponse(BaseModel):
    weights_used: Weights
    ranking: list[RankedPart]


class SensitivityRequest(RankRequest):
    grid_divisions: int = Field(default=20, ge=4, le=50)      # 20 -> 5% steps, 231 combinations
    mc_samples: int = Field(default=2000, ge=0, le=20000)
    relative_noise: float = Field(default=0.25, gt=0, le=1)   # +/-25% on each weight
    seed: int = 42
    sweep_step_percent: int = Field(default=5, ge=1, le=25)


class PartRankStats(BaseModel):
    part: str
    win_share: float        # share of the weight grid where this part ranks #1
    min_rank: int
    max_rank: int
    mean_rank: float


class SweepPoint(BaseModel):
    weight: float           # value of the varied weight, 0..1
    winner: str
    scores: dict[str, float]


class Sweep(BaseModel):
    criterion: str
    points: list[SweepPoint]


class Breakpoint(BaseModel):
    criterion: str
    at_weight: float        # varied weight at which the winner changes
    from_part: str
    to_part: str


class NearestFlip(BaseModel):
    weights: Weights
    winner: str
    weight_moved: float     # share of total weight that must move between criteria


class SensitivityReport(BaseModel):
    baseline_weights: Weights
    baseline_ranking: list[RankedPart]
    baseline_winner: str
    grid_divisions: int
    grid_points: int
    baseline_winner_grid_share: float
    monte_carlo_samples: int
    relative_noise: float
    baseline_winner_mc_share: float | None
    part_stats: list[PartRankStats]
    pure_criterion_winners: dict[str, str]
    sweeps: list[Sweep]
    breakpoints: list[Breakpoint]
    nearest_flip: NearestFlip | None
    robustness: str         # "robust" | "moderate" | "sensitive"
    summary: str