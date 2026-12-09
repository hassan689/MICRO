from collections import Counter

from .config import DEFAULT_CONFIG, SeverityConfig, normalize_label
from .models import Detection, ScoredDefect, Severity, Verdict, VerdictReport


def _box_area(box: list[float]) -> float:
    x1, y1, x2, y2 = box
    return abs(x2 - x1) * abs(y2 - y1)


def assess(
    detections: list[Detection | dict],
    image_width: int | None = None,
    image_height: int | None = None,
    config: SeverityConfig = DEFAULT_CONFIG,
) -> VerdictReport:
    """Turn raw detections into a PASS / REVIEW / REJECT verdict with reasons."""
    parsed = [d if isinstance(d, Detection) else Detection(**d) for d in detections]

    defects: list[ScoredDefect] = []
    ignored = 0
    for det in parsed:
        if det.score < config.min_confidence:
            ignored += 1
            continue
        label = normalize_label(det.label)
        sev = config.class_severity.get(label, config.unknown_class_severity)
        points = config.severity_weight[sev] * det.score
        defects.append(
            ScoredDefect(
                label=label,
                score=round(det.score, 4),
                box=det.box,
                severity=sev,
                points=round(points, 3),
            )
        )

    total = round(sum(d.points for d in defects), 3)
    by_class = Counter(d.label for d in defects)
    by_sev = Counter(d.severity.value for d in defects)

    reasons: list[str] = []
    verdict = Verdict.PASS

    confident_critical = [
        d for d in defects
        if d.severity == Severity.CRITICAL and d.score >= config.critical_reject_confidence
    ]
    weak_critical = [
        d for d in defects
        if d.severity == Severity.CRITICAL and d.score < config.critical_reject_confidence
    ]

    # ---- REJECT rules ----
    if confident_critical:
        verdict = Verdict.REJECT
        names = ", ".join(sorted({d.label for d in confident_critical}))
        reasons.append(
            f"{len(confident_critical)} critical defect(s) ({names}) "
            f"at confidence >= {config.critical_reject_confidence:.2f}"
        )
    if total >= config.reject_points:
        verdict = Verdict.REJECT
        reasons.append(f"Total severity points {total} >= reject limit {config.reject_points}")
    if len(defects) >= config.max_defects_before_reject:
        verdict = Verdict.REJECT
        reasons.append(f"{len(defects)} defects >= limit {config.max_defects_before_reject}")

    # ---- REVIEW rules (only if not already rejected) ----
    if verdict != Verdict.REJECT:
        if weak_critical:
            verdict = Verdict.REVIEW
            reasons.append(
                f"{len(weak_critical)} low-confidence critical detection(s); human check needed"
            )
        if total >= config.review_points:
            verdict = Verdict.REVIEW
            reasons.append(f"Total severity points {total} >= review limit {config.review_points}")

    if not reasons:
        if defects:
            reasons.append("Only minor, low-impact findings below the review limit")
        else:
            reasons.append("No defects detected above the confidence threshold")

    # ---- Density metrics ----
    density = None
    area_fraction = None
    if image_width and image_height:
        image_area = image_width * image_height
        density = round(len(defects) / (image_area / 1_000_000), 3)
        defect_area = sum(_box_area(d.box) for d in defects)
        area_fraction = round(min(defect_area / image_area, 1.0), 5)

    return VerdictReport(
        verdict=verdict,
        total_points=total,
        reasons=reasons,
        defect_count=len(defects),
        counts_by_class=dict(by_class),
        counts_by_severity=dict(by_sev),
        defects=sorted(defects, key=lambda d: d.points, reverse=True),
        ignored_low_confidence=ignored,
        defects_per_megapixel=density,
        defect_area_fraction=area_fraction,
    )