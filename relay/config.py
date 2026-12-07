"""Configuration dataclasses and YAML loader for RELAY."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    """Data source and local cache configuration."""

    cache_dir: Path = Path("data_cache")
    raw_repo_base_url: str = (
        "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
    )
    lfs_repo_base_url: str = (
        "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"
    )
    bodypose_hf_base_url: str = (
        "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main"
    )
    tracking_fps: float = 10.0
    pose_fps: float = 25.0
    chunk_size_frames: int = 5000
    request_timeout_s: int = 60


@dataclass
class PreprocessingConfig:
    """Velocity estimation, coordinate validation, and synchronization settings."""

    smoothing_window_frames: int = 5
    smoothing_polyorder: int = 2
    max_player_speed_mps: float = 12.5
    max_ball_speed_mps: float = 40.0
    pitch_margin_m: float = 5.0
    default_pitch_length_m: float = 105.0
    default_pitch_width_m: float = 68.0
    max_frame_gap_for_velocity: int = 2


@dataclass
class CoverageConfig:
    """Physics-informed defensive coverage model parameters."""

    reaction_time_s: float = 0.25
    defender_max_speed_mps: float = 8.0
    defender_accel_mps2: float = 5.5
    ball_pass_speed_mps: float = 18.0
    pass_horizon_s: float = 1.2
    interception_margin_s: float = 0.20
    max_cover_distance_m: float = 12.0
    lane_corridor_half_width_m: float = 2.5
    extrapolated_uncertainty_penalty_s: float = 0.15
    coverage_score_threshold: float = 0.50
    hysteresis_exit_threshold: float = 0.40


@dataclass
class HandoverConfig:
    """Temporal handover detection and noise-filtering parameters."""

    min_prior_coverage_s: float = 0.40
    min_gap_duration_s: float = 0.20
    max_gap_duration_s: float = 5.00
    min_restored_coverage_s: float = 0.30
    max_interruption_gap_s: float = 0.20
    ignore_already_uncovered: bool = True
    require_in_play_phase: bool = True
    exclude_set_plays: bool = True
    min_detected_share: float = 0.50


@dataclass
class ExposureConfig:
    """Exposure scoring and pass-exploitation horizon configuration."""

    exploitation_horizon_s: float = 2.0
    danger_goal_x_weight: float = 0.45
    danger_centrality_weight: float = 0.20
    danger_open_lane_weight: float = 0.35


@dataclass
class BodyPoseConfig:
    """Body pose quality gating and orientation estimation parameters."""

    max_joint_mae_cm: float = 15.0
    min_shoulder_width_m: float = 0.15
    max_shoulder_width_m: float = 0.60
    min_hip_width_m: float = 0.12
    max_hip_width_m: float = 0.50
    smoothing_window_frames: int = 5
    orientation_penalty_gain_s: float = 0.25


@dataclass
class RelayConfig:
    """Top-level configuration container for the RELAY analytics engine."""

    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    coverage: CoverageConfig = field(default_factory=CoverageConfig)
    handover: HandoverConfig = field(default_factory=HandoverConfig)
    exposure: ExposureConfig = field(default_factory=ExposureConfig)
    bodypose: BodyPoseConfig = field(default_factory=BodyPoseConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        raw = asdict(self)
        raw["data"]["cache_dir"] = str(self.data.cache_dir)
        return raw

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RelayConfig":
        """Build configuration from a nested dictionary, tolerating partial overrides."""
        data_dict = dict(payload.get("data", {}))
        if "cache_dir" in data_dict:
            data_dict["cache_dir"] = Path(data_dict["cache_dir"])
        return cls(
            data=DataConfig(**data_dict),
            preprocessing=PreprocessingConfig(**payload.get("preprocessing", {})),
            coverage=CoverageConfig(**payload.get("coverage", {})),
            handover=HandoverConfig(**payload.get("handover", {})),
            exposure=ExposureConfig(**payload.get("exposure", {})),
            bodypose=BodyPoseConfig(**payload.get("bodypose", {})),
        )

    @classmethod
    def from_yaml(cls, path: Path | str) -> "RelayConfig":
        """Load configuration from a YAML file."""
        content = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(content)

    def to_yaml(self, path: Path | str) -> None:
        """Write configuration to a YAML file."""
        Path(path).write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False),
            encoding="utf-8",
        )
