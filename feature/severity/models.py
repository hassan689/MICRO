from enum import Enum

from pydantic import BaseModel, Field


class Severity(str, Enum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


class Verdict(str, Enum):
    PASS = "PASS"
    REVIEW = "REVIEW"
    REJECT = "REJECT"


class Detection(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)
    box: list[float] = Field(min_length=4, max_length=4)  # [x1, y1, x2, y2] in pixels


class ScoredDefect(BaseModel):
    label: str
    score: float
    box: list[float]
    severity: Severity
    points: float


class VerdictRequest(BaseModel):
    detections: list[Detection]
    image_width: int | None = Field(default=None, gt=0)
    image_height: int | None = Field(default=None, gt=0)


class VerdictReport(BaseModel):
    verdict: Verdict
    total_points: float
    reasons: list[str]
    defect_count: int
    counts_by_class: dict[str, int]
    counts_by_severity: dict[str, int]
    defects: list[ScoredDefect]
    ignored_low_confidence: int
    defects_per_megapixel: float | None = None
    defect_area_fraction: float | None = None