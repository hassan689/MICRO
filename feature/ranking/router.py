from fastapi import APIRouter, HTTPException

from .models import (
    RankRequest, RankResponse, ScoringConfig, SensitivityReport, SensitivityRequest, Weights,
)
from .sample_data import SAMPLE_CANDIDATES
from .scoring import rank_candidates
from .sensitivity import analyze

router = APIRouter(prefix="/api/ranking", tags=["ranking"])


@router.get("/defaults")
def defaults() -> dict:
    return {"weights": Weights().model_dump(), "scoring": ScoringConfig().model_dump()}


@router.get("/sample")
def sample() -> dict:
    return {
        "candidates": [c.model_dump() for c in SAMPLE_CANDIDATES],
        "weights": Weights().model_dump(),
    }


@router.post("/custom", response_model=RankResponse)
def custom_ranking(req: RankRequest) -> RankResponse:
    try:
        ranking = rank_candidates(req.candidates, req.weights, req.scoring)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return RankResponse(weights_used=req.weights.normalized(), ranking=ranking)


@router.post("/sensitivity", response_model=SensitivityReport)
def sensitivity(req: SensitivityRequest) -> SensitivityReport:
    try:
        return analyze(
            req.candidates, req.weights, req.scoring,
            grid_divisions=req.grid_divisions,
            mc_samples=req.mc_samples,
            relative_noise=req.relative_noise,
            seed=req.seed,
            sweep_step_percent=req.sweep_step_percent,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc