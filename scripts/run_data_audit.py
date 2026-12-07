"""Stream-ingest and audit SkillCorner Open Data matches for RELAY Phase 2."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import polars as pl

from relay.config import RelayConfig
from relay.events import load_dynamic_events, load_phases_of_play
from relay.preprocessing import audit_match_quality, preprocess_match
from relay.tracking import (
    fetch_matches_index,
    load_match_metadata,
    load_tracking_tables,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("relay.audit")

BODYPOSE_MATCHES = {1925299, 1996435}


def audit_matches(match_ids: list[int] | None = None, limit: int | None = None) -> list[dict]:
    cfg = RelayConfig()
    index = fetch_matches_index(cfg.data)
    all_ids = [int(m["id"]) for m in index]
    target_ids = match_ids if match_ids else all_ids
    if limit is not None:
        target_ids = target_ids[:limit]

    reports: list[dict] = []
    for mid in target_ids:
        logger.info("Auditing match %s...", mid)
        meta = load_match_metadata(mid, cfg.data)
        frames_raw, players_raw = load_tracking_tables(mid, cfg.data)
        events_df = load_dynamic_events(mid, cfg.data)
        phases_df = load_phases_of_play(mid, cfg.data)
        frames_norm, players_norm = preprocess_match(
            frames_raw, players_raw, meta, phases_df=phases_df,
            fps=cfg.data.tracking_fps, config=cfg.preprocessing,
        )
        rep = audit_match_quality(
            metadata=meta,
            frames_raw_df=frames_raw,
            players_raw_df=players_raw,
            frames_norm_df=frames_norm,
            players_norm_df=players_norm,
            events_df=events_df,
            phases_df=phases_df,
            config=cfg.preprocessing,
            bodypose_available=(mid in BODYPOSE_MATCHES),
        )
        reports.append(rep.to_dict())

    out_dir = Path(cfg.data.cache_dir) / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_quality_report.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )
    summary_rows = [
        {k: v for k, v in r.items() if k != "dynamic_events_by_type"}
        for r in reports
    ]
    pl.DataFrame(summary_rows).write_csv(out_dir / "data_quality_summary.csv")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit SkillCorner Open Data matches.")
    parser.add_argument("--matches", nargs="*", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    reports = audit_matches(match_ids=args.matches, limit=args.limit)
    print(f"Audited {len(reports)} match(es).")
    for r in reports:
        print(
            f"  {r['match_id']} ({r['status']}): frames={r['total_frames']:,} "
            f"active={r['active_frames']:,} det_player={r['player_detected_share']:.1%} "
            f"ball_det={r['ball_detected_share']:.1%} events={r['dynamic_events_total']:,} "
            f"sync_det_err={r['sync_detected_median_coord_err_m']} "
            f"sync_ext_err={r['sync_extrapolated_median_coord_err_m']}"
        )


if __name__ == "__main__":
    main()
