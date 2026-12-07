"""Body-pose orientation estimation, Orientation Readiness Penalty (ORP), and Model A vs Model B evaluation."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
import zipfile
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import polars as pl
import requests

from relay.config import BodyPoseConfig, DataConfig

logger = logging.getLogger(__name__)

BODYPOSE_MANIFEST_URL = (
    "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/bodypose/MANIFEST.json"
)
BODYPOSE_SAMPLE_URL = (
    "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/bodypose/sample_1925299_phase406.jsonl.gz"
)


def fetch_bodypose_manifest(config: DataConfig | None = None) -> dict[str, Any]:
    """Fetch and cache SkillCorner `data/bodypose/MANIFEST.json`."""
    cfg = config or DataConfig()
    dest = Path(cfg.cache_dir) / "bodypose" / "MANIFEST.json"
    if not dest.exists() or dest.stat().st_size == 0:
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(BODYPOSE_MANIFEST_URL, timeout=cfg.request_timeout_s)
        resp.raise_for_status()
        dest.write_text(resp.text, encoding="utf-8")
    return json.loads(dest.read_text(encoding="utf-8"))


def ensure_bodypose_sample(config: DataConfig | None = None) -> Path:
    """Download and cache the committed phase-406 bodypose sample (`sample_1925299_phase406.jsonl.gz`)."""
    cfg = config or DataConfig()
    dest = Path(cfg.cache_dir) / "bodypose" / "sample_1925299_phase406.jsonl.gz"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".gz.part")
    with requests.get(BODYPOSE_SAMPLE_URL, stream=True, timeout=cfg.request_timeout_s) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    return dest


def download_bodypose_match(
    match_id: int,
    config: DataConfig | None = None,
    verify_sha256: bool = True,
) -> Path:
    """Download full match bodypose `.jsonl.zip` from Hugging Face (~620-650 MB) with resume/size check."""
    cfg = config or DataConfig()
    manifest = fetch_bodypose_manifest(cfg)
    if str(match_id) not in manifest.get("matches", {}):
        raise KeyError(f"Match {match_id} has no published bodypose archive. Available: {list(manifest.get('matches', {}))}")

    rel_file = manifest["matches"][str(match_id)]["file"]
    file_meta = manifest["files"][rel_file]
    expected_bytes = int(file_meta["size_bytes"])
    expected_sha = str(file_meta["sha256"])

    dest = Path(cfg.cache_dir) / "bodypose" / f"{match_id}.jsonl.zip"
    if dest.exists() and dest.stat().st_size == expected_bytes:
        if not verify_sha256 or _sha256_file(dest) == expected_sha:
            return dest

    url = f"{cfg.bodypose_hf_base_url}/{rel_file}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".zip.part")
    logger.info("Streaming bodypose archive %s (%d MB) -> %s", url, expected_bytes // (1024 * 1024), dest)
    with requests.get(url, stream=True, timeout=max(cfg.request_timeout_s, 600)) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)

    if verify_sha256:
        actual_sha = _sha256_file(dest)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA256 mismatch for {dest}: expected {expected_sha}, got {actual_sha}")
    return dest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def iter_bodypose_records(path: Path | str) -> Iterator[dict[str, Any]]:
    """Stream pose frames from `.jsonl.gz`, `.jsonl.zip`, or plain `.jsonl` in constant memory."""
    p = Path(path)
    name = p.name.lower()
    if name.endswith(".jsonl.gz") or name.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    elif name.endswith(".zip"):
        member = p.name[:-4]  # e.g. 1925299.jsonl
        with zipfile.ZipFile(p) as zf:
            target = member if member in zf.namelist() else zf.namelist()[0]
            with zf.open(target) as fh:
                for line in fh:
                    if line:
                        yield json.loads(line)
    else:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def fold_pose_to_tracking_frame(pose_frame: int, pose_fps: float = 25.0, tracking_fps: float = 10.0) -> int:
    """Fold a 25 FPS pose frame onto the 10 FPS tracking grid (`round half-up`)."""
    return int(math.floor(pose_frame * (tracking_fps / pose_fps) + 0.5))


def pair_orientation_rad(lx: float, ly: float, rx: float, ry: float) -> tuple[float | None, float]:
    """Compute ground-plane facing angle in `(-pi, pi]` and joint pair width in meters.

    SkillCorner convention: left->right axis rotated +90 deg points forward:
    `fx = -(ry - ly)`, `fy = rx - lx`.
    """
    dx, dy = rx - lx, ry - ly
    width = math.hypot(dx, dy)
    if width < 1e-6:
        return None, width
    fx, fy = -dy, dx
    return math.atan2(fy, fx), width


def extract_pose_orientation_table(
    records: Iterable[dict[str, Any]],
    config: BodyPoseConfig | None = None,
    pose_fps: float = 25.0,
    tracking_fps: float = 10.0,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Stream pose records into a compact per-(player_id, tracking_frame) orientation table.

    Applies explicit quality gates for missing joints, shoulder/hip anatomical width,
    and per-joint `p90_mae_cm`. Only exact/nearest tracking-grid alignment frames
    (`pose_frame % 5 == 0` preferred, otherwise closest folded frame) are retained
    when aggregating to 10 FPS tracking frames.
    """
    cfg = config or BodyPoseConfig()

    stats = {
        "pose_frames_seen": 0,
        "player_frames_seen": 0,
        "no_joints": 0,
        "shoulders_missing": 0,
        "hips_missing": 0,
        "shoulders_reliable": 0,
        "hips_reliable": 0,
        "torso_reliable": 0,
    }

    rows: list[dict[str, Any]] = []
    for rec in records:
        stats["pose_frames_seen"] += 1
        p_frame = int(rec["frame"])
        t_frame = fold_pose_to_tracking_frame(p_frame, pose_fps=pose_fps, tracking_fps=tracking_fps)
        is_exact_sync = (p_frame % 5 == 0)
        period = rec.get("period")

        for p in rec.get("player_data") or []:
            stats["player_frames_seen"] += 1
            joints = p.get("joints")
            if not joints:
                stats["no_joints"] += 1
                continue

            ls = joints.get("lShoulder")
            rs = joints.get("rShoulder")
            lh = joints.get("lHip")
            rh = joints.get("rHip")

            s_ang: float | None = None
            s_width: float | None = None
            s_err: float | None = None
            s_ok = False
            if ls and rs:
                s_ang, s_width = pair_orientation_rad(ls["xyz"][0], ls["xyz"][1], rs["xyz"][0], rs["xyz"][1])
                s_err = max(float(ls.get("p90_mae_cm") or math.inf), float(rs.get("p90_mae_cm") or math.inf))
                s_ok = (
                    s_ang is not None
                    and cfg.min_shoulder_width_m <= s_width <= cfg.max_shoulder_width_m
                    and s_err <= cfg.max_joint_mae_cm
                )
                if s_ok:
                    stats["shoulders_reliable"] += 1
            else:
                stats["shoulders_missing"] += 1

            h_ang: float | None = None
            h_width: float | None = None
            h_err: float | None = None
            h_ok = False
            if lh and rh:
                h_ang, h_width = pair_orientation_rad(lh["xyz"][0], lh["xyz"][1], rh["xyz"][0], rh["xyz"][1])
                h_err = max(float(lh.get("p90_mae_cm") or math.inf), float(rh.get("p90_mae_cm") or math.inf))
                h_ok = (
                    h_ang is not None
                    and cfg.min_hip_width_m <= h_width <= cfg.max_hip_width_m
                    and h_err <= cfg.max_joint_mae_cm
                )
                if h_ok:
                    stats["hips_reliable"] += 1
            else:
                stats["hips_missing"] += 1

            if not s_ok and not h_ok:
                continue

            stats["torso_reliable"] += 1
            if s_ok and h_ok and s_ang is not None and h_ang is not None:
                ws = 1.0 / max(s_err or 10.0, 1.0)
                wh = 1.0 / max(h_err or 10.0, 1.0)
                vx = ws * math.cos(s_ang) + wh * math.cos(h_ang)
                vy = ws * math.sin(s_ang) + wh * math.sin(h_ang)
                heading_rad = math.atan2(vy, vx)
                twist_deg = abs((math.degrees(s_ang - h_ang) + 180.0) % 360.0 - 180.0)
                src = "both"
                err_cm = min(s_err or 99.0, h_err or 99.0)
            elif s_ok and s_ang is not None:
                heading_rad = s_ang
                twist_deg = None
                src = "shoulders_only"
                err_cm = s_err
            else:
                heading_rad = float(h_ang)  # type: ignore[arg-type]
                twist_deg = None
                src = "hips_only"
                err_cm = h_err

            rows.append(
                {
                    "pose_frame": p_frame,
                    "frame": t_frame,
                    "is_exact_sync": is_exact_sync,
                    "period": int(period) if period is not None else None,
                    "player_id": int(p["player_id"]),
                    "pose_x_raw": float(p["x"]) if p.get("x") is not None else None,
                    "pose_y_raw": float(p["y"]) if p.get("y") is not None else None,
                    "heading_raw_rad": heading_rad,
                    "heading_raw_deg": math.degrees(heading_rad),
                    "shoulder_deg": math.degrees(s_ang) if s_ang is not None else None,
                    "hip_deg": math.degrees(h_ang) if h_ang is not None else None,
                    "torso_twist_deg": twist_deg,
                    "pose_err_cm": None if err_cm == math.inf else err_cm,
                    "orientation_source": src,
                }
            )

    if not rows:
        return pl.DataFrame(
            schema={
                "frame": pl.Int32,
                "period": pl.Int8,
                "player_id": pl.Int64,
                "pose_frame": pl.Int32,
                "is_exact_sync": pl.Boolean,
                "pose_x_raw": pl.Float64,
                "pose_y_raw": pl.Float64,
                "heading_raw_rad": pl.Float64,
                "heading_raw_deg": pl.Float64,
                "shoulder_deg": pl.Float64,
                "hip_deg": pl.Float64,
                "torso_twist_deg": pl.Float64,
                "pose_err_cm": pl.Float64,
                "orientation_source": pl.String,
            }
        ), stats

    df = pl.DataFrame(rows).with_columns(
        pl.col("frame").cast(pl.Int32),
        pl.col("period").cast(pl.Int8),
        pl.col("pose_frame").cast(pl.Int32),
    )

    # Collapse 25 FPS -> 10 FPS tracking grid: prefer exact sync (pose_frame % 5 == 0), then lowest error
    df = (
        df.sort(["player_id", "frame", "is_exact_sync", "pose_err_cm"], descending=[False, False, True, False])
        .unique(subset=["player_id", "frame"], keep="first")
        .sort(["frame", "player_id"])
    )
    return df, stats


def compute_orientation_readiness_penalty(
    heading_norm_rad: np.ndarray,
    target_dx: np.ndarray,
    target_dy: np.ndarray,
    penalty_gain_s: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute alignment angle (deg) and Orientation Readiness Penalty (ORP in seconds).

    ORP(theta) = penalty_gain_s * (1 - cos(theta)) / 2 in [0, penalty_gain_s],
    where theta is the angular difference between defender body facing vector
    and the vector from defender toward the attacker / interception target.
    """
    h = np.asarray(heading_norm_rad, dtype=np.float64)
    dx = np.asarray(target_dx, dtype=np.float64)
    dy = np.asarray(target_dy, dtype=np.float64)

    target_ang = np.arctan2(dy, dx)
    diff = (h - target_ang + np.pi) % (2.0 * np.pi) - np.pi
    misalign_deg = np.abs(np.degrees(diff))
    orp = float(penalty_gain_s) * (1.0 - np.cos(diff)) / 2.0
    valid = np.isfinite(h) & np.isfinite(dx) & np.isfinite(dy) & ((dx ** 2 + dy ** 2) > 1e-12)
    orp = np.where(valid, orp, np.nan)
    misalign_deg = np.where(valid, misalign_deg, np.nan)
    return misalign_deg, orp


def attach_pose_features_to_windows(
    causal_df: pl.DataFrame,
    pose_df: pl.DataFrame,
    players_norm_df: pl.DataFrame,
    frames_norm_df: pl.DataFrame,
    penalty_gain_s: float = 0.25,
) -> pl.DataFrame:
    """Join defender body-orientation and ORP onto causal exposure windows in normalized coordinates."""
    if causal_df.is_empty() or pose_df.is_empty():
        return causal_df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("def_heading_misalign_deg"),
            pl.lit(None, dtype=pl.Float64).alias("def_orp_s"),
            pl.lit(None, dtype=pl.Float64).alias("def_torso_twist_deg"),
            pl.lit(None, dtype=pl.Float64).alias("def_pose_err_cm"),
            pl.lit(False, dtype=pl.Boolean).alias("has_reliable_pose"),
        )

    # Get flip_sign per frame and defender raw/norm position at frame_start
    f_ctx = frames_norm_df.select(["frame", "flip_sign"]).rename({"frame": "frame_start"})
    def_pos = players_norm_df.select(
        [
            pl.col("frame").alias("frame_start"),
            pl.col("player_id").alias("outgoing_defender_id"),
            pl.col("x_norm").alias("out_def_x_norm"),
            pl.col("y_norm").alias("out_def_y_norm"),
            pl.col("is_detected").alias("out_def_is_detected"),
        ]
    )
    pose_sel = pose_df.select(
        [
            pl.col("frame").alias("frame_start"),
            pl.col("player_id").alias("outgoing_defender_id"),
            "heading_raw_rad",
            "torso_twist_deg",
            "pose_err_cm",
        ]
    )

    joined = (
        causal_df.join(f_ctx, on="frame_start", how="left")
        .join(def_pos, on=["frame_start", "outgoing_defender_id"], how="left")
        .join(pose_sel, on=["frame_start", "outgoing_defender_id"], how="left")
    )

    # Rotate raw heading by pi when flip_sign == -1
    flip = joined["flip_sign"].fill_null(1.0).to_numpy()
    raw_rad = joined["heading_raw_rad"].to_numpy()
    norm_rad = np.where(flip < 0, raw_rad + np.pi, raw_rad)

    tdx = (joined["attacker_x_start"] - joined["out_def_x_norm"]).to_numpy()
    tdy = (joined["attacker_y_start"] - joined["out_def_y_norm"]).to_numpy()
    misalign_deg, orp_s = compute_orientation_readiness_penalty(
        norm_rad, tdx, tdy, penalty_gain_s=penalty_gain_s
    )

    has_pose = np.isfinite(orp_s)
    return joined.with_columns(
        pl.Series("def_heading_misalign_deg", misalign_deg, dtype=pl.Float64),
        pl.Series("def_orp_s", orp_s, dtype=pl.Float64),
        pl.col("torso_twist_deg").alias("def_torso_twist_deg"),
        pl.col("pose_err_cm").alias("def_pose_err_cm"),
        pl.Series("has_reliable_pose", has_pose, dtype=pl.Boolean),
    )
