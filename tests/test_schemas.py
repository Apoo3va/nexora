"""Result schemas: every committed report must be valid, and inconsistencies must be caught."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from nexora.core.schemas import SCHEMA_VERSION, EvaluationReport, SchemaError
from nexora.core.stats import wilson_interval
from nexora.sim.scenes import PANDA_XML

ROOT = Path(__file__).resolve().parents[1]
NOT_REPORTS = {"physics_sweep", "stack_ablation", "smolvla_probe"}  # their own formats
REPORTS = sorted(p for p in (ROOT / "docs" / "results").glob("*.json") if p.stem not in NOT_REPORTS)


def test_wilson_interval_known_values():
    assert wilson_interval(0, 50) == (0.0, 0.071)
    assert wilson_interval(50, 50) == (0.929, 1.0)
    assert wilson_interval(49, 50) == (0.895, 0.996)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


@pytest.mark.parametrize("path", REPORTS, ids=lambda p: p.stem)
def test_committed_report_is_valid(path):
    original = json.loads(path.read_text())
    report = EvaluationReport.from_dict(original)  # raises SchemaError if inconsistent
    rewritten = report.to_dict()
    rewritten.pop("schema_version")
    original.pop("schema_version", None)
    original = {k: v for k, v in original.items() if v is not None}  # null means "not set"
    assert rewritten == original  # loading and saving changes nothing else


def test_reports_exist():
    assert len(REPORTS) >= 20


def _report() -> dict:
    return json.loads(REPORTS[0].read_text())


def test_inconsistent_success_count_is_rejected():
    data = _report()
    data["successes"] += 1
    with pytest.raises(SchemaError, match="successes"):
        EvaluationReport.from_dict(data)


def test_repeated_seed_is_rejected():
    data = _report()
    data["results"][1]["seed"] = data["results"][0]["seed"]
    with pytest.raises(SchemaError, match="repeated seeds"):
        EvaluationReport.from_dict(data)


def test_unknown_field_is_rejected():
    data = _report()
    data["sucess_rate"] = 1.0  # typo
    with pytest.raises(SchemaError, match="unknown fields"):
        EvaluationReport.from_dict(data)


def test_schema_2_requires_cubes_moved():
    data = _report()
    data["schema_version"] = 2
    for episode in data["results"]:
        episode.pop("cubes_moved", None)
    with pytest.raises(SchemaError, match="cubes_moved"):
        EvaluationReport.from_dict(data)


@pytest.mark.skipif(not PANDA_XML.is_file(), reason="Panda assets missing")
def test_evaluate_script_writes_a_valid_schema_2_report(tmp_path):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--episodes", "2"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    report = EvaluationReport.load(tmp_path / "runs" / "scripted_easy_seed0.json")
    assert report.schema_version == SCHEMA_VERSION
    assert report.successes == 2
    assert all(e.cubes_moved == ["red"] for e in report.results)
