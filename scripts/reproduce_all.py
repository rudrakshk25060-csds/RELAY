"""Authoritative reproducibility & integrity orchestrator for RELAY (Phases 2-4).

Supports three modes:
1. `--verify-only`: Verify all 40 frozen SHA-256 artifact hashes and local cache status
   without modifying files or rerunning pipelines.
2. `--phases <phase...>`: Run specific pipeline stages (`audit`, `phase2`, `bodypose`,
   `phase3a`, `phase3b`, `phase3c`, `phase4`, or `all`).
3. Overwrite safety: Refuses to overwrite existing frozen outputs unless `--allow-overwrite`
   is explicitly passed.

Never invokes legacy Phase 1 scripts (`generate_figures.py`, `run_sensitivity_and_errors.py`,
or `run_causal_cohort_check.py`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from relay.config import RelayConfig

CORE_PHASES = ("audit", "phase2", "phase3a", "phase3b", "phase3c", "phase4")
ALL_PHASES = ("audit", "phase2", "bodypose", "phase3a", "phase3b", "phase3c", "phase4")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_artifacts(
    manifest_path: Path | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify every SHA-256 checksum recorded in the Phase 4 integrity manifest."""
    cfg = RelayConfig()
    base = root_dir or Path(".")
    m_path = manifest_path or (base / cfg.data.cache_dir / "research" / "phase4_consolidation" / "artifact_integrity_manifest.json")
    if not m_path.exists():
        raise FileNotFoundError(
            f"Integrity manifest not found at `{m_path}`. Cannot verify frozen artifacts without `phase4_consolidation/artifact_integrity_manifest.json`."
        )

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    entries = manifest.get("frozen_artifacts", [])
    if not entries:
        raise ValueError(f"Integrity manifest `{m_path}` contains zero `frozen_artifacts` entries.")

    missing: list[str] = []
    mismatched: list[dict[str, str]] = []
    verified = 0

    for entry in entries:
        rel_p = Path(entry["path"])
        p = rel_p if rel_p.is_absolute() else (base / rel_p)
        if not p.exists():
            missing.append(str(rel_p))
            continue
        actual_hash = _sha256(p)
        expected_hash = str(entry["sha256"])
        if actual_hash != expected_hash:
            mismatched.append({"path": str(rel_p), "expected": expected_hash, "actual": actual_hash})
        else:
            verified += 1

    ok = len(missing) == 0 and len(mismatched) == 0
    return {
        "ok": ok,
        "manifest_path": str(m_path),
        "total_expected": len(entries),
        "verified": verified,
        "missing": missing,
        "mismatched": mismatched,
    }


def _phase_outputs_map(cache_dir: Path) -> dict[str, list[Path]]:
    res = cache_dir / "research"
    return {
        "audit": [cache_dir / "audit" / "data_quality_report.json"],
        "phase2": [
            res / "causal_v2" / "research_results_v2.json",
            res / "causal_v2" / "prospective_cohort.parquet",
            res / "causal_v2" / "oof_predictions.parquet",
        ],
        "bodypose": [
            res / "causal_v2" / "bodypose_results_v2.json",
            res / "causal_v2" / "pose_windows_v2.parquet",
        ],
        "phase3a": [
            res / "causal_v3_ablation" / "ablation_results.json",
            res / "causal_v3_ablation" / "oof_predictions.parquet",
        ],
        "phase3b": [
            res / "phase3b_validity" / "claim_evidence_matrix.json",
            res / "phase3b_validity" / "construct_and_event_audit.json",
        ],
        "phase3c": [
            res / "phase3c_measurement_repair" / "corrected_handovers.parquet",
            res / "phase3c_measurement_repair" / "event_category_counts.json",
        ],
        "phase4": [
            res / "phase4_consolidation" / "authoritative_results_summary.json",
            res / "phase4_consolidation" / "artifact_integrity_manifest.json",
        ],
    }


def check_phase_prerequisites(
    phases: list[str],
    cache_dir: Path,
    allow_network_fetch: bool = False,
    allow_overwrite: bool = False,
) -> None:
    """Validate required inputs and overwrite guards before running any requested phase."""
    res = cache_dir / "research"
    outputs_map = _phase_outputs_map(cache_dir)
    planned = set(phases)

    # 1. Check frozen-output overwrite guard
    if not allow_overwrite:
        existing_frozen: list[str] = []
        for ph in phases:
            for out_p in outputs_map.get(ph, []):
                if out_p.exists():
                    existing_frozen.append(str(out_p))
        if existing_frozen:
            preview = ", ".join(existing_frozen[:4])
            raise FileExistsError(
                f"Refusing to overwrite {len(existing_frozen)} existing frozen artifact(s) (e.g. {preview}). "
                "Use `--verify-only` to verify SHA-256 hashes, or pass `--allow-overwrite` explicitly to regenerate."
            )

    # 2. Check cached match tracking/event inputs unless remote fetch is explicitly allowed
    needs_tracking = any(p in planned for p in ("audit", "phase2", "bodypose", "phase3a", "phase3b", "phase3c"))
    if needs_tracking and not allow_network_fetch:
        matches_json = cache_dir / "matches.json"
        matches_dir = cache_dir / "matches"
        if not matches_json.exists() or not matches_dir.exists():
            raise FileNotFoundError(
                f"Missing local SkillCorner match cache (`{matches_json}` / `{matches_dir}`). "
                "Populate cached matches first or pass `--fetch-missing` to allow HTTPS download from SkillCorner Open Data."
            )
        cached_dirs = [d for d in matches_dir.iterdir() if d.is_dir()]
        if len(cached_dirs) < 20:
            raise FileNotFoundError(
                f"Found only {len(cached_dirs)} match folders under `{matches_dir}` (expected 20). "
                "Pass `--fetch-missing` to download missing matches from SkillCorner Open Data."
            )

    if "bodypose" in planned and not allow_network_fetch:
        bp_dir = cache_dir / "bodypose"
        needed_bp = [bp_dir / "1925299_pose_orientation.parquet", bp_dir / "1996435_pose_orientation.parquet"]
        missing_bp = [str(p) for p in needed_bp if not p.exists()]
        if missing_bp:
            raise FileNotFoundError(
                f"Missing cached body-pose parquet(s): {', '.join(missing_bp)}. "
                "Pass `--fetch-missing` to download ~1.25 GB pose archives from HuggingFace `SkillCorner/opendata-bodypose`."
            )

    # 3. Check upstream phase dependency artifacts unless produced earlier in the same run
    if "phase3a" in planned and "phase2" not in planned:
        req = res / "causal_v2" / "prospective_cohort.parquet"
        if not req.exists():
            raise FileNotFoundError(
                f"Phase 3A requires `{req}` from Phase 2. Run `--phases phase2` first or include `phase2` in `--phases`."
            )

    if "phase3b" in planned:
        for req_name, producer in [
            ("causal_v2/retrospective_handovers.parquet", "phase2"),
            ("causal_v2/prospective_cohort.parquet", "phase2"),
            ("causal_v2/bodypose_results_v2.json", "bodypose"),
        ]:
            req_p = res / req_name
            if not req_p.exists() and producer not in planned:
                raise FileNotFoundError(
                    f"Phase 3B requires `{req_p}`. Run `{producer}` first or include `{producer}` in `--phases`."
                )

    if "phase3c" in planned and "phase2" not in planned:
        req = res / "causal_v2" / "retrospective_handovers.parquet"
        if not req.exists():
            raise FileNotFoundError(
                f"Phase 3C requires `{req}` (for old-vs-new baseline comparison). Run `--phases phase2` first."
            )

    if "phase4" in planned:
        reqs = [
            ("causal_v2/research_results_v2.json", "phase2"),
            ("causal_v2/bodypose_results_v2.json", "bodypose"),
            ("causal_v3_ablation/ablation_results.json", "phase3a"),
            ("phase3b_validity/claim_evidence_matrix.json", "phase3b"),
            ("phase3c_measurement_repair/corrected_handovers.parquet", "phase3c"),
        ]
        for rel, prod in reqs:
            req_p = res / rel
            if not req_p.exists() and prod not in planned:
                raise FileNotFoundError(
                    f"Phase 4 consolidation requires `{req_p}` from `{prod}`. Run `{prod}` first or run `--phases all --include-bodypose`."
                )


def run_phases(
    phases: list[str],
    allow_network_fetch: bool = False,
    allow_overwrite: bool = False,
) -> None:
    """Execute selected authoritative RELAY research phases in strict dependency order."""
    cfg = RelayConfig()
    cache_dir = Path(cfg.data.cache_dir)
    check_phase_prerequisites(
        phases=phases,
        cache_dir=cache_dir,
        allow_network_fetch=allow_network_fetch,
        allow_overwrite=allow_overwrite,
    )

    # Order phases cleanly according to canonical dependency sequence
    ordered = [p for p in ALL_PHASES if p in phases]
    for ph in ordered:
        print(f"=== Running RELAY phase: {ph} ===")
        if ph == "audit":
            from scripts.run_data_audit import audit_matches

            audit_matches()
        elif ph == "phase2":
            from scripts.generate_figures_v2 import main as generate_figures_v2
            from scripts.run_research_pipeline import run_all_matches

            run_all_matches()
            generate_figures_v2()
        elif ph == "bodypose":
            from scripts.run_bodypose_study import run_bodypose_study

            run_bodypose_study(full=True, causal_v2=True)
        elif ph == "phase3a":
            from scripts.run_phase3a_ablation import main as run_phase3a

            run_phase3a()
        elif ph == "phase3b":
            from scripts.run_phase3b_audit import main as run_phase3b

            run_phase3b()
        elif ph == "phase3c":
            from scripts.run_phase3c_measurement_repair import main as run_phase3c

            run_phase3c()
        elif ph == "phase4":
            from scripts.build_phase4_consolidation import main as run_phase4

            run_phase4()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Authoritative RELAY Research Orchestrator & Integrity Verifier (Phases 2-4)."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify all 40 frozen artifact SHA-256 hashes without rerunning pipelines.",
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        choices=[*ALL_PHASES, "all"],
        default=["all"],
        help="Phases to run in dependency order (default: all core tracking phases; add --include-bodypose for 1.25 GB pose stage).",
    )
    parser.add_argument(
        "--include-bodypose",
        action="store_true",
        help="Include the 2-match body-pose stage (`bodypose`) when `--phases all` is selected.",
    )
    parser.add_argument(
        "--fetch-missing",
        action="store_true",
        help="Allow downloading missing SkillCorner / HuggingFace datasets if not cached locally.",
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Explicitly allow overwriting existing frozen research outputs.",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        try:
            report = verify_frozen_artifacts()
        except (FileNotFoundError, ValueError) as exc:
            print(f"[VERIFY FAIL] {exc}", file=sys.stderr)
            return 1
        print(
            f"Verified {report['verified']}/{report['total_expected']} frozen artifacts "
            f"(missing={len(report['missing'])}, mismatched={len(report['mismatched'])}) "
            f"against {report['manifest_path']}."
        )
        if not report["ok"]:
            for m in report["missing"]:
                print(f"  MISSING: {m}", file=sys.stderr)
            for mm in report["mismatched"]:
                print(f"  HASH MISMATCH: {mm['path']}", file=sys.stderr)
            return 1
        print("[VERIFY PASS] All frozen SHA-256 digests match.")
        return 0

    selected = list(CORE_PHASES) if "all" in args.phases else list(dict.fromkeys(args.phases))
    if "all" in args.phases and args.include_bodypose and "bodypose" not in selected:
        selected.append("bodypose")

    try:
        run_phases(
            phases=selected,
            allow_network_fetch=args.fetch_missing,
            allow_overwrite=args.allow_overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"[REPRODUCE BLOCKED] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
