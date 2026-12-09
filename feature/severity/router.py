from dataclasses import asdict

from fastapi import APIRouter

from .config import DEFAULT_CONFIG
from .engine import assess
from .models import VerdictReport, VerdictRequest

router = APIRouter(prefix="/api/verdict", tags=["verdict"])


@router.post("", response_model=VerdictReport)
def post_verdict(req: VerdictRequest) -> VerdictReport:
    return assess(req.detections, req.image_width, req.image_height)


@router.get("/rules")
def get_rules() -> dict:
    cfg = asdict(DEFAULT_CONFIG)
    cfg["class_severity"] = {k: v.value for k, v in DEFAULT_CONFIG.class_severity.items()}
    cfg["severity_weight"] = {k.value: v for k, v in DEFAULT_CONFIG.severity_weight.items()}
    cfg["unknown_class_severity"] = DEFAULT_CONFIG.unknown_class_severity.value
    return cfg