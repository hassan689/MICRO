import base64
import io
import zipfile

import pytest
from PIL import Image

from reporting import build_pdf, prepare_report
from reporting.csv_export import build_zip, defects_csv, summary_csv
from reporting.schemas import ReportRequest


def png_b64(size=(320, 240)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, (20, 120, 60)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def make_request(**overrides) -> ReportRequest:
    data = dict(
        board_id="B-001",
        operator="Hassan",
        image_b64=png_b64(),
        detections=[
            {"label": "open", "score": 0.97, "box": [10, 10, 60, 40]},
            {"label": "spur", "score": 0.80, "box": [100, 100, 120, 115]},
        ],
        circuit={
            "component_ref": "Q1", "component_value": "BC237", "footprint": "TO-92",
            "pins": [{"pin": "1", "net": "D11-K"}, {"pin": "2", "net": "R8"}, {"pin": "3", "net": "GND"}],
            "highest_rail_v": 13, "safety_margin": 2.5, "min_vds_v": 32.5, "min_current_a": 0.1,
        },
        parts=[
            {"rank": 1, "part": "BS170", "price_usd": 0.19, "score": 78, "comment": "Wins on cost"},
            {"rank": 2, "part": "ZVN3306A", "price_usd": 0.33, "score": 22, "stale": True, "quote_age_days": 72},
        ],
        rejected_parts=[{"part": "2N7000", "reason": "Reversed pinout"}],
        notes=["Sample note"],
    )
    data.update(overrides)
    return ReportRequest(**data)


def test_pdf_is_valid():
    pdf = build_pdf(prepare_report(make_request()))
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 2000


def test_pdf_without_image_or_extras():
    req = ReportRequest(detections=[])
    pdf = build_pdf(prepare_report(req))
    assert pdf.startswith(b"%PDF")


def test_pdf_handles_non_latin_text():
    pdf = build_pdf(prepare_report(make_request(operator="Ali \u0627\u062d\u0645\u062f", notes=["<b>bold</b> & more"])))
    assert pdf.startswith(b"%PDF")


def test_bad_base64_raises_value_error():
    with pytest.raises(ValueError):
        prepare_report(make_request(image_b64="not-base64!!"))


def test_non_image_bytes_rejected():
    junk = base64.b64encode(b"hello world").decode()
    with pytest.raises(ValueError):
        prepare_report(make_request(image_b64=junk))


def test_data_url_accepted():
    prepared = prepare_report(make_request(image_b64="data:image/png;base64," + png_b64()))
    assert prepared.annotated_png is not None


def test_density_uses_image_size():
    prepared = prepare_report(make_request())
    assert prepared.verdict.defects_per_megapixel is not None
    assert prepared.image_size == (320, 240)


def test_csv_formula_injection_is_neutralised():
    prepared = prepare_report(make_request(board_id="=HYPERLINK(\"http://x\")"))
    text = summary_csv(prepared).decode("utf-8-sig")
    assert "'=HYPERLINK" in text


def test_defects_csv_rows():
    prepared = prepare_report(make_request())
    lines = defects_csv(prepared).decode("utf-8-sig").strip().splitlines()
    assert lines[0].startswith("index,class,severity")
    assert len(lines) == 3  # header + 2 defects


def test_zip_contents():
    prepared = prepare_report(make_request())
    with zipfile.ZipFile(io.BytesIO(build_zip(prepared))) as zf:
        names = set(zf.namelist())
    assert {"summary.csv", "defects.csv", "circuit.csv", "parts.csv", "annotated_board.png"} <= names


def test_endpoints():
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from reporting import router

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    body = make_request().model_dump(mode="json")

    r = client.post("/api/report/pdf", json=body)
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    assert "attachment" in r.headers["content-disposition"]

    r = client.post("/api/report/csv?section=parts", json=body)
    assert r.status_code == 200 and "BS170" in r.text

    r = client.post("/api/report/csv?section=nope", json=body)
    assert r.status_code == 422

    bad = dict(body, image_b64="@@@")
    assert client.post("/api/report/pdf", json=bad).status_code == 422

    assert client.post("/api/report/csv/zip", json=body).status_code == 200