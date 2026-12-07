"""Dynamic events and phases-of-play ingestion for SkillCorner Open Data."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd
import polars as pl

from relay.config import DataConfig
from relay.tracking import download_file

logger = logging.getLogger(__name__)

_BOOL_STRING_COLS = (
    "penalty_area_start",
    "penalty_area_end",
    "targeted",
    "received",
    "received_in_space",
    "lead_to_shot",
    "lead_to_goal",
    "high_pass",
    "one_touch",
    "quick_pass",
    "carry",
    "forward_momentum",
    "is_header",
    "hand_pass",
    "pass_ahead",
    "passing_option_at_pass_moment",
    "passing_option_at_player_possession_start",
    "dangerous",
    "difficult_pass_target",
    "predicted_passing_option",
    "player_targeted_dangerous",
    "player_targeted_difficult_pass_target",
    "is_player_possession_start_matched",
    "is_player_possession_end_matched",
    "is_previous_pass_matched",
    "is_pass_reception_matched",
    "fully_extrapolated",
    "team_possession_loss_in_phase",
    "team_possession_lead_to_goal",
    "team_possession_lead_to_shot",
)

_INT_COLS = (
    "index",
    "match_id",
    "frame_start",
    "frame_end",
    "frame_physical_start",
    "minute_start",
    "second_start",
    "period",
    "player_id",
    "player_in_possession_id",
    "team_id",
    "team_in_possession_id",
    "player_targeted_id",
    "phase_index",
    "peak_passing_option_frame",
)

_FLOAT_COLS = (
    "duration",
    "x_start",
    "y_start",
    "x_end",
    "y_end",
    "player_in_possession_x_start",
    "player_in_possession_y_start",
    "player_in_possession_x_end",
    "player_in_possession_y_end",
    "player_targeted_x_pass",
    "player_targeted_y_pass",
    "player_targeted_x_reception",
    "player_targeted_y_reception",
    "player_targeted_xpass_completion",
    "player_targeted_xthreat",
    "xpass_completion",
    "xthreat",
    "passing_option_score",
    "interplayer_distance",
    "separation_start",
    "separation_end",
    "speed_avg",
)


def _normalize_dataframe_types(
    df: pl.DataFrame,
    bool_cols: Iterable[str] = _BOOL_STRING_COLS,
    int_cols: Iterable[str] = _INT_COLS,
    float_cols: Iterable[str] = _FLOAT_COLS,
) -> pl.DataFrame:
    """Safely cast known columns if present, tolerating missing fields."""
    exprs: list[pl.Expr] = []
    schema = df.schema
    for col in df.columns:
        dtype = schema[col]
        if col in int_cols and dtype != pl.Int64:
            exprs.append(pl.col(col).cast(pl.Float64, strict=False).cast(pl.Int64, strict=False).alias(col))
        elif col in float_cols and dtype != pl.Float64:
            exprs.append(pl.col(col).cast(pl.Float64, strict=False).alias(col))
        elif col in bool_cols and dtype == pl.String:
            exprs.append(
                pl.when(pl.col(col).str.to_lowercase() == "true")
                .then(True)
                .when(pl.col(col).str.to_lowercase() == "false")
                .then(False)
                .otherwise(None)
                .alias(col)
            )
    return df.with_columns(exprs) if exprs else df


def ensure_dynamic_events_file(
    match_id: int,
    config: DataConfig | None = None,
    overwrite: bool = False,
) -> Path:
    """Ensure `{match_id}_dynamic_events.csv` is cached locally."""
    cfg = config or DataConfig()
    dest = Path(cfg.cache_dir) / "matches" / str(match_id) / f"{match_id}_dynamic_events.csv"
    url = f"{cfg.raw_repo_base_url}/matches/{match_id}/{match_id}_dynamic_events.csv"
    return download_file(url, dest, timeout_s=cfg.request_timeout_s, overwrite=overwrite)


def ensure_phases_file(
    match_id: int,
    config: DataConfig | None = None,
    overwrite: bool = False,
) -> Path:
    """Ensure `{match_id}_phases_of_play.csv` is cached locally."""
    cfg = config or DataConfig()
    dest = Path(cfg.cache_dir) / "matches" / str(match_id) / f"{match_id}_phases_of_play.csv"
    url = f"{cfg.raw_repo_base_url}/matches/{match_id}/{match_id}_phases_of_play.csv"
    return download_file(url, dest, timeout_s=cfg.request_timeout_s, overwrite=overwrite)


def load_dynamic_events(
    match_id: int,
    config: DataConfig | None = None,
    local_path: Path | str | None = None,
    as_pandas: bool = False,
) -> pl.DataFrame | pd.DataFrame:
    """Load `{match_id}_dynamic_events.csv` with schema-tolerant type normalization."""
    path = (
        Path(local_path)
        if local_path is not None
        else ensure_dynamic_events_file(match_id, config=config)
    )
    df = pl.read_csv(
        path,
        infer_schema_length=5000,
        null_values=["", "NA", "null", "None"],
        ignore_errors=True,
    )
    df = _normalize_dataframe_types(df)
    return df.to_pandas() if as_pandas else df


def load_phases_of_play(
    match_id: int,
    config: DataConfig | None = None,
    local_path: Path | str | None = None,
    as_pandas: bool = False,
) -> pl.DataFrame | pd.DataFrame:
    """Load `{match_id}_phases_of_play.csv` with schema-tolerant type normalization."""
    path = (
        Path(local_path)
        if local_path is not None
        else ensure_phases_file(match_id, config=config)
    )
    df = pl.read_csv(
        path,
        infer_schema_length=5000,
        null_values=["", "NA", "null", "None"],
        ignore_errors=True,
    )
    df = _normalize_dataframe_types(df)
    return df.to_pandas() if as_pandas else df


def extract_pass_events(events_df: pl.DataFrame | pd.DataFrame) -> pl.DataFrame:
    """Extract pass attempts from `player_possession` rows in SkillCorner dynamic events.

    A pass attempt is identified by `event_type == 'player_possession'` where
    `end_type == 'pass'` or `pass_outcome` is non-null.
    """
    df = pl.from_pandas(events_df) if isinstance(events_df, pd.DataFrame) else events_df
    if df.is_empty() or "event_type" not in df.columns:
        return df.head(0)

    cond = pl.col("event_type") == "player_possession"
    has_pass = pl.lit(False)
    if "end_type" in df.columns:
        has_pass = has_pass | (pl.col("end_type") == "pass")
    if "pass_outcome" in df.columns:
        has_pass = has_pass | pl.col("pass_outcome").is_not_null()

    passes = df.filter(cond & has_pass)
    if "pass_outcome" in passes.columns:
        passes = passes.with_columns(
            (pl.col("pass_outcome") == "successful").alias("is_pass_successful")
        )
    else:
        passes = passes.with_columns(pl.lit(None, dtype=pl.Boolean).alias("is_pass_successful"))
    return passes
