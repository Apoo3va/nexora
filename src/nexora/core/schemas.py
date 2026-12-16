"""Versioned schemas for evaluation results, with consistency checks.

Every evaluation writes one `EvaluationReport` (JSON) containing one `EpisodeResult` per scene.
Units: metres for distances, degrees for `cube_yaw_deg`, seconds for times; positions are in
the world frame (metres; +x points away from the robot base, +z up).

Schema versions:
- 1: original reports (no `schema_version` field, no `cubes_moved`).
- 2: adds `schema_version`, per-episode `cubes_moved` and the report counts of episodes where
  no cube or the wrong cube moved.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from nexora.core.stats import wilson_interval

SCHEMA_VERSION = 2


class SchemaError(ValueError):
    """A report does not match the schema or is internally inconsistent."""


def _build(cls, data: dict):
    """Create a dataclass from a dict, rejecting unknown fields and reporting missing ones."""
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise SchemaError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
    try:
        return cls(**data)
    except TypeError as exc:  # missing required field
        raise SchemaError(f"{cls.__name__}: {exc}") from exc


def _without_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


@dataclass
class EpisodeResult:
    seed: int
    instruction: str
    cube_xy: list[float]
    cube_yaw_deg: float
    target_xy: list[float]
    success: bool
    placement_error_m: float
    # Optional: recorded from schema 2, or only by some policies (vision).
    cubes_moved: list[str] | None = None
    found_object: bool | None = None
    found_target: bool | None = None
    object_estimate_error_m: float | None = None
    target_estimate_error_m: float | None = None

    @classmethod
    def from_dict(cls, data: dict) -> EpisodeResult:
        return _build(cls, data)

    def to_dict(self) -> dict:
        return _without_none(asdict(self))

    def validate(self) -> None:
        if len(self.cube_xy) != 2 or len(self.target_xy) != 2:
            raise SchemaError(f"seed {self.seed}: cube_xy and target_xy need 2 values")
        if self.placement_error_m < 0:
            raise SchemaError(f"seed {self.seed}: negative placement error")
        if not -45.0 <= self.cube_yaw_deg <= 45.0:
            raise SchemaError(f"seed {self.seed}: cube_yaw_deg outside [-45, 45]")


@dataclass
class EvaluationReport:
    experiment: str
    policy: str
    difficulty: str
    use_rotation: bool
    nexora_version: str
    mujoco_version: str
    python: str
    episodes: int
    successes: int
    success_rate: float
    success_rate_95ci: list[float]
    mean_placement_error_m: float
    wall_time_s: float
    results: list[EpisodeResult]
    checkpoint: str | None = None
    episodes_no_cube_moved: int | None = None
    episodes_wrong_cube_moved: int | None = None
    schema_version: int = 1  # reports written before versioning have no field: version 1

    @classmethod
    def from_dict(cls, data: dict) -> EvaluationReport:
        data = dict(data)
        data["results"] = [EpisodeResult.from_dict(e) for e in data.get("results", [])]
        report = _build(cls, data)
        report.validate()
        return report

    @classmethod
    def load(cls, path: str | Path) -> EvaluationReport:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        summary = _without_none({k: v for k, v in asdict(self).items() if k != "results"})
        return {**summary, "results": [e.to_dict() for e in self.results]}  # results last

    def save(self, path: str | Path) -> None:
        self.validate()
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    def validate(self) -> None:
        """Check that the summary numbers agree with the episodes they summarise."""
        name = self.experiment
        if self.schema_version not in (1, SCHEMA_VERSION):
            raise SchemaError(f"{name}: unsupported schema_version {self.schema_version}")
        if self.episodes != len(self.results):
            raise SchemaError(f"{name}: episodes={self.episodes} but {len(self.results)} results")
        for episode in self.results:
            episode.validate()
        seeds = [e.seed for e in self.results]
        if len(set(seeds)) != len(seeds):
            raise SchemaError(f"{name}: repeated seeds")
        successes = sum(e.success for e in self.results)
        if successes != self.successes:
            raise SchemaError(
                f"{name}: successes={self.successes} but {successes} episodes succeed"
            )
        if abs(self.success_rate - round(successes / self.episodes, 3)) > 1e-9:
            raise SchemaError(f"{name}: success_rate does not match successes/episodes")
        lo, hi = self.success_rate_95ci
        if (lo, hi) != wilson_interval(successes, self.episodes):
            raise SchemaError(f"{name}: success_rate_95ci is not the Wilson interval")
        mean_error = sum(e.placement_error_m for e in self.results) / self.episodes
        if abs(self.mean_placement_error_m - mean_error) > 1e-4:
            raise SchemaError(f"{name}: mean_placement_error_m does not match the episodes")
        if self.schema_version >= 2:
            if any(e.cubes_moved is None for e in self.results):
                raise SchemaError(f"{name}: schema 2 needs cubes_moved for every episode")
            no_cube = sum(not e.cubes_moved for e in self.results)
            if no_cube != self.episodes_no_cube_moved:
                raise SchemaError(f"{name}: episodes_no_cube_moved does not match the episodes")
            wrong = sum(
                any(c not in e.instruction.split() for c in e.cubes_moved) for e in self.results
            )
            if wrong != self.episodes_wrong_cube_moved:
                raise SchemaError(f"{name}: episodes_wrong_cube_moved does not match")


@dataclass
class EvaluationConfig:
    """What an evaluation run was asked to do (recorded for reproducibility)."""

    policy: str
    difficulty: str
    episodes: int
    seed: int
    use_rotation: bool = True
    checkpoint: str | None = None
    max_seconds: float | None = None

    @property
    def experiment(self) -> str:
        suffix = "" if self.use_rotation else "_norot"
        return f"{self.policy}_{self.difficulty}{suffix}_seed{self.seed}"
