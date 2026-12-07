"""Streaming ingestion and caching for SkillCorner match metadata and tracking data."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from relay.config import DataConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MatchMetadata:
    """Structured metadata parsed from SkillCorner `{match_id}_match.json`."""

    match_id: int
    date_time: str | None
    status: str | None
    home_team_id: int
    home_team_name: str
    home_team_short: str
    away_team_id: int
    away_team_name: str
    away_team_short: str
    home_team_score: int | None
    away_team_score: int | None
    pitch_length: float
    pitch_width: float
    home_team_side: tuple[str, ...]
    match_periods: list[dict[str, Any]]
    players: pl.DataFrame
    raw: dict[str, Any]


def parse_timestamp_seconds(ts: str | None) -> float | None:
    """Convert SkillCorner timestamp (`HH:MM:SS.ff` or `MM:SS.f`) to seconds."""
    if ts is None or not isinstance(ts, str) or not ts.strip():
        return None
    parts = ts.strip().split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60.0 + float(parts[1])
        return float(parts[0])
    except ValueError:
        return None


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def download_file(
    url: str,
    dest: Path,
    timeout_s: int = 60,
    overwrite: bool = False,
) -> Path:
    """Stream-download a file to disk atomically via a `.part` temporary file."""
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return dest

    _ensure_parent(dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    with requests.get(url, stream=True, timeout=timeout_s) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_matches_index(
    config: DataConfig | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Fetch and cache SkillCorner `data/matches.json`."""
    cfg = config or DataConfig()
    dest = Path(cfg.cache_dir) / "matches.json"
    url = f"{cfg.raw_repo_base_url}/matches.json"
    download_file(url, dest, timeout_s=cfg.request_timeout_s, overwrite=overwrite)
    return json.loads(dest.read_text(encoding="utf-8"))


def ensure_match_metadata_file(
    match_id: int,
    config: DataConfig | None = None,
    overwrite: bool = False,
) -> Path:
    """Ensure `{match_id}_match.json` is cached locally."""
    cfg = config or DataConfig()
    dest = Path(cfg.cache_dir) / "matches" / str(match_id) / f"{match_id}_match.json"
    url = f"{cfg.raw_repo_base_url}/matches/{match_id}/{match_id}_match.json"
    return download_file(url, dest, timeout_s=cfg.request_timeout_s, overwrite=overwrite)


def ensure_tracking_jsonl_file(
    match_id: int,
    config: DataConfig | None = None,
    overwrite: bool = False,
) -> Path:
    """Ensure `{match_id}_tracking_extrapolated.jsonl` is cached locally from Git LFS media endpoint."""
    cfg = config or DataConfig()
    dest = (
        Path(cfg.cache_dir)
        / "matches"
        / str(match_id)
        / f"{match_id}_tracking_extrapolated.jsonl"
    )
    url = (
        f"{cfg.lfs_repo_base_url}/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl"
    )
    return download_file(url, dest, timeout_s=max(cfg.request_timeout_s, 180), overwrite=overwrite)


def parse_match_metadata(raw: dict[str, Any], default_length: float = 105.0, default_width: float = 68.0) -> MatchMetadata:
    """Parse raw match JSON dictionary into typed `MatchMetadata`."""
    home = raw.get("home_team") or {}
    away = raw.get("away_team") or {}
    home_id = int(home.get("id", -1))
    away_id = int(away.get("id", -1))

    player_rows: list[dict[str, Any]] = []
    for p in raw.get("players") or []:
        role = p.get("player_role") or {}
        pt_total = (p.get("playing_time") or {}).get("total") or {}
        team_id = int(p["team_id"]) if p.get("team_id") is not None else -1
        if team_id == home_id:
            side_label = "home"
        elif team_id == away_id:
            side_label = "away"
        else:
            side_label = "unknown"

        pos_acronym = role.get("acronym")
        pos_group = role.get("position_group")
        is_gk = (pos_acronym == "GK") or (role.get("name") == "Goalkeeper")

        player_rows.append(
            {
                "player_id": int(p["id"]),
                "team_id": team_id,
                "team_side": side_label,
                "first_name": p.get("first_name"),
                "last_name": p.get("last_name"),
                "short_name": p.get("short_name"),
                "number": p.get("number"),
                "role_id": role.get("id"),
                "role_name": role.get("name"),
                "role_acronym": pos_acronym,
                "position_group": pos_group,
                "is_goalkeeper": bool(is_gk),
                "start_frame": pt_total.get("start_frame"),
                "end_frame": pt_total.get("end_frame"),
                "minutes_played": pt_total.get("minutes_played"),
                "trackable_object": p.get("trackable_object"),
            }
        )

    players_df = (
        pl.DataFrame(player_rows)
        if player_rows
        else pl.DataFrame(
            schema={
                "player_id": pl.Int64,
                "team_id": pl.Int64,
                "team_side": pl.String,
                "first_name": pl.String,
                "last_name": pl.String,
                "short_name": pl.String,
                "number": pl.Int64,
                "role_id": pl.Int64,
                "role_name": pl.String,
                "role_acronym": pl.String,
                "position_group": pl.String,
                "is_goalkeeper": pl.Boolean,
                "start_frame": pl.Int64,
                "end_frame": pl.Int64,
                "minutes_played": pl.Float64,
                "trackable_object": pl.Int64,
            }
        )
    )

    pitch_length = float(raw.get("pitch_length") or default_length)
    pitch_width = float(raw.get("pitch_width") or default_width)
    home_side = tuple(raw.get("home_team_side") or ())

    return MatchMetadata(
        match_id=int(raw["id"]),
        date_time=raw.get("date_time"),
        status=raw.get("status"),
        home_team_id=home_id,
        home_team_name=str(home.get("name") or ""),
        home_team_short=str(home.get("short_name") or ""),
        away_team_id=away_id,
        away_team_name=str(away.get("name") or ""),
        away_team_short=str(away.get("short_name") or ""),
        home_team_score=raw.get("home_team_score"),
        away_team_score=raw.get("away_team_score"),
        pitch_length=pitch_length,
        pitch_width=pitch_width,
        home_team_side=home_side,
        match_periods=list(raw.get("match_periods") or []),
        players=players_df,
        raw=raw,
    )


def load_match_metadata(
    match_id: int,
    config: DataConfig | None = None,
    local_path: Path | str | None = None,
) -> MatchMetadata:
    """Load and parse `{match_id}_match.json` from local path or cache/remote."""
    path = (
        Path(local_path)
        if local_path is not None
        else ensure_match_metadata_file(match_id, config=config)
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return parse_match_metadata(raw)


_FRAMES_ARROW_SCHEMA = pa.schema(
    [
        ("frame", pa.int32()),
        ("timestamp", pa.string()),
        ("timestamp_s", pa.float64()),
        ("period", pa.int8()),
        ("ball_x", pa.float32()),
        ("ball_y", pa.float32()),
        ("ball_z", pa.float32()),
        ("ball_is_detected", pa.bool_()),
        ("possession_player_id", pa.int64()),
        ("possession_group", pa.string()),
        ("n_players", pa.int16()),
    ]
)

_PLAYERS_ARROW_SCHEMA = pa.schema(
    [
        ("frame", pa.int32()),
        ("period", pa.int8()),
        ("player_id", pa.int64()),
        ("x", pa.float32()),
        ("y", pa.float32()),
        ("is_detected", pa.bool_()),
    ]
)


def iter_tracking_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    """Yield decoded frame records from a tracking JSONL file line-by-line."""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def convert_tracking_jsonl_to_parquet(
    jsonl_path: Path | str,
    frames_parquet_path: Path | str,
    players_parquet_path: Path | str,
    chunk_size_frames: int = 5000,
) -> tuple[Path, Path]:
    """Stream tracking JSONL into two typed Parquet tables with bounded memory."""
    jsonl_path = Path(jsonl_path)
    frames_out = Path(frames_parquet_path)
    players_out = Path(players_parquet_path)
    _ensure_parent(frames_out)
    _ensure_parent(players_out)

    frames_tmp = frames_out.with_suffix(".parquet.part")
    players_tmp = players_out.with_suffix(".parquet.part")

    frame_cols: dict[str, list[Any]] = {name: [] for name in _FRAMES_ARROW_SCHEMA.names}
    player_cols: dict[str, list[Any]] = {name: [] for name in _PLAYERS_ARROW_SCHEMA.names}

    frames_writer = pq.ParquetWriter(frames_tmp, _FRAMES_ARROW_SCHEMA, compression="zstd")
    players_writer = pq.ParquetWriter(players_tmp, _PLAYERS_ARROW_SCHEMA, compression="zstd")

    def _flush() -> None:
        if frame_cols["frame"]:
            f_table = pa.table(frame_cols, schema=_FRAMES_ARROW_SCHEMA)
            frames_writer.write_table(f_table)
            for lst in frame_cols.values():
                lst.clear()
        if player_cols["frame"]:
            p_table = pa.table(player_cols, schema=_PLAYERS_ARROW_SCHEMA)
            players_writer.write_table(p_table)
            for lst in player_cols.values():
                lst.clear()

    try:
        for idx, rec in enumerate(iter_tracking_jsonl(jsonl_path), start=1):
            frame_id = rec.get("frame")
            if frame_id is None:
                continue
            period = rec.get("period")
            ts = rec.get("timestamp")
            ball = rec.get("ball_data") or {}
            poss = rec.get("possession") or {}
            pdata = rec.get("player_data") or []

            frame_cols["frame"].append(int(frame_id))
            frame_cols["timestamp"].append(ts)
            frame_cols["timestamp_s"].append(parse_timestamp_seconds(ts))
            frame_cols["period"].append(int(period) if period is not None else None)
            frame_cols["ball_x"].append(float(ball["x"]) if ball.get("x") is not None else None)
            frame_cols["ball_y"].append(float(ball["y"]) if ball.get("y") is not None else None)
            frame_cols["ball_z"].append(float(ball["z"]) if ball.get("z") is not None else None)
            frame_cols["ball_is_detected"].append(
                bool(ball["is_detected"]) if ball.get("is_detected") is not None else None
            )
            frame_cols["possession_player_id"].append(
                int(poss["player_id"]) if poss.get("player_id") is not None else None
            )
            frame_cols["possession_group"].append(poss.get("group"))
            frame_cols["n_players"].append(len(pdata))

            for p in pdata:
                pid = p.get("player_id")
                if pid is None:
                    continue
                player_cols["frame"].append(int(frame_id))
                player_cols["period"].append(int(period) if period is not None else None)
                player_cols["player_id"].append(int(pid))
                player_cols["x"].append(float(p["x"]) if p.get("x") is not None else None)
                player_cols["y"].append(float(p["y"]) if p.get("y") is not None else None)
                player_cols["is_detected"].append(
                    bool(p["is_detected"]) if p.get("is_detected") is not None else False
                )

            if idx % chunk_size_frames == 0:
                _flush()
        _flush()
    finally:
        frames_writer.close()
        players_writer.close()

    frames_tmp.replace(frames_out)
    players_tmp.replace(players_out)
    return frames_out, players_out


def load_tracking_tables(
    match_id: int,
    config: DataConfig | None = None,
    local_jsonl_path: Path | str | None = None,
    use_parquet_cache: bool = True,
    as_pandas: bool = False,
) -> tuple[pl.DataFrame | pd.DataFrame, pl.DataFrame | pd.DataFrame]:
    """Load `(frames_df, players_tracking_df)` for a match via streaming Parquet cache.

    Args:
        match_id: SkillCorner match identifier.
        config: Optional `DataConfig`.
        local_jsonl_path: Optional pre-existing JSONL file path (skips download).
        use_parquet_cache: Cache parsed frames/players as compressed Parquet files.
        as_pandas: Return Pandas DataFrames instead of Polars DataFrames.

    Returns:
        Tuple of `(frames_df, players_tracking_df)`.
    """
    cfg = config or DataConfig()
    match_dir = Path(cfg.cache_dir) / "matches" / str(match_id)
    frames_pq = match_dir / f"{match_id}_frames.parquet"
    players_pq = match_dir / f"{match_id}_players_tracking.parquet"

    if use_parquet_cache and frames_pq.exists() and players_pq.exists():
        frames_df = pl.read_parquet(frames_pq)
        players_df = pl.read_parquet(players_pq)
    else:
        jsonl_path = (
            Path(local_jsonl_path)
            if local_jsonl_path is not None
            else ensure_tracking_jsonl_file(match_id, config=cfg)
        )
        convert_tracking_jsonl_to_parquet(
            jsonl_path=jsonl_path,
            frames_parquet_path=frames_pq,
            players_parquet_path=players_pq,
            chunk_size_frames=cfg.chunk_size_frames,
        )
        frames_df = pl.read_parquet(frames_pq)
        players_df = pl.read_parquet(players_pq)

    if as_pandas:
        return frames_df.to_pandas(), players_df.to_pandas()
    return frames_df, players_df
