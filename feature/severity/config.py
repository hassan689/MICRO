from dataclasses import dataclass, field

from .models import Severity

# Maps any spelling of a class name to one canonical name.
LABEL_ALIASES = {
    "open": "open",
    "short": "short",
    "mouse_bite": "mouse_bite",
    "mousebite": "mouse_bite",
    "spur": "spur",
    "copper": "extra_copper",
    "extra_copper": "extra_copper",
    "spurious_copper": "extra_copper",
    "pin_hole": "pin_hole",
    "pinhole": "pin_hole",
}


def normalize_label(label: str) -> str:
    key = label.strip().lower().replace(" ", "_").replace("-", "_")
    return LABEL_ALIASES.get(key, key)


@dataclass
class SeverityConfig:
    # Severity of each defect class (edit to match factory policy).
    class_severity: dict[str, Severity] = field(default_factory=lambda: {
        "open": Severity.CRITICAL,
        "short": Severity.CRITICAL,
        "mouse_bite": Severity.MAJOR,
        "extra_copper": Severity.MAJOR,
        "spur": Severity.MINOR,
        "pin_hole": Severity.MINOR,
    })
    # Points added per defect = severity weight * detection confidence.
    severity_weight: dict[Severity, float] = field(default_factory=lambda: {
        Severity.CRITICAL: 10.0,
        Severity.MAJOR: 3.0,
        Severity.MINOR: 1.0,
    })
    # Detections below this confidence are ignored completely.
    min_confidence: float = 0.25
    # A critical defect at or above this confidence rejects the board outright.
    critical_reject_confidence: float = 0.50
    # Total weighted points needed for REVIEW / REJECT.
    review_points: float = 1.0
    reject_points: float = 12.0
    # This many confident defects (any class) rejects the board.
    max_defects_before_reject: int = 6
    # Severity used for classes missing from class_severity (conservative).
    unknown_class_severity: Severity = Severity.MAJOR


DEFAULT_CONFIG = SeverityConfig()