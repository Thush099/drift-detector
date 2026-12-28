"""CLI entry point for streaming concept drift detection and adaptive retraining."""

from __future__ import annotations

import argparse
import csv
import logging
import sys

from config import DriftDetectorConfig
from src.detectors import DriftEvent
from src.pipeline import DriftDetectorPipeline, PipelineResult
from src.utils import generate_concept_drift_stream


def build_parser() -> argparse.ArgumentParser:
    defaults = DriftDetectorConfig()
    parser = argparse.ArgumentParser(
        description="Streaming concept drift detection using ADWIN and Page-Hinkley tests."
    )
    parser.add_argument(
        "--detector",
        choices=["adwin", "page_hinkley", "both"],
        default=defaults.detector,
        help="Drift detection algorithm(s) to evaluate.",
    )
    parser.add_argument(
        "--data-size",
        type=int,
        default=defaults.data_size,
        help="Total number of streaming observations to generate.",
    )
    parser.add_argument(
        "--drift-at",
        type=int,
        default=defaults.drift_at,
        help="Stream index at which concept drift begins.",
    )
    parser.add_argument(
        "--shift-magnitude",
        type=float,
        default=defaults.shift_magnitude,
        help="Target concept shift magnitude applied at drift onset.",
    )
    parser.add_argument(
        "--drift-type",
        choices=["abrupt", "gradual"],
        default=defaults.drift_type,
        help="Type of concept drift transition.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help="Random seed for stream generation and model initialization.",
    )
    parser.add_argument(
        "--fail-on",
        choices=["none", "drift"],
        default="none",
        help=(
            "Exit non-zero to gate a pipeline: 'drift' fails when the stream "
            "produced any drift event. Default 'none' always exits 0."
        ),
    )
    parser.add_argument(
        "--drift-events-csv",
        "--drift_events_csv",
        dest="drift_events_csv",
        default=None,
        help="Optional path to write one row per detected drift event to a CSV.",
    )
    return parser


EVENTS_CSV_FIELDS = ("step", "detector", "pre_mean", "post_mean", "magnitude")


def write_events_csv(events: list[DriftEvent], path: str) -> None:
    """Write one row per detected drift event to a CSV."""
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(EVENTS_CSV_FIELDS)
        for event in events:
            writer.writerow(
                [
                    event.step,
                    event.detector,
                    event.pre_mean,
                    event.post_mean,
                    event.magnitude,
                ]
            )


def exit_code_for(result: PipelineResult, fail_on: str) -> int:
    """Map a pipeline result to a process exit code under the chosen gate.

    Returns 0 when the gate is satisfied and 1 when the run should fail the
    calling pipeline. ``fail_on`` must be one of ``none`` or ``drift``; unknown
    values raise ``ValueError`` so a typo cannot silently disable gating.
    """
    if fail_on not in {"none", "drift"}:
        raise ValueError(f"fail_on must be one of 'none', 'drift'; got {fail_on!r}")
    if fail_on == "none":
        return 0
    return 1 if result.events else 0


logger = logging.getLogger("drift_detector")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    warmup_size = min(
        100,
        max(20, args.drift_at // 2 if args.drift_at > 0 else args.data_size // 5),
        args.data_size - 1,
    )
    try:
        X, y = generate_concept_drift_stream(
            data_size=args.data_size,
            drift_at=args.drift_at,
            shift_magnitude=args.shift_magnitude,
            drift_type=args.drift_type,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))

    pipeline = DriftDetectorPipeline(
        detector=args.detector,
        warmup_size=warmup_size,
        seed=args.seed,
    )
    try:
        result = pipeline.run(X, y, drift_at=args.drift_at)
    except ValueError as exc:
        parser.error(str(exc))
    if args.drift_events_csv:
        try:
            write_events_csv(result.events, args.drift_events_csv)
        except OSError as exc:
            print(
                f"error: cannot write drift events CSV '{args.drift_events_csv}': {exc}",
                file=sys.stderr,
            )
            return 2
        print(f"Drift events written to {args.drift_events_csv}")
    print(result.format_summary())
    return exit_code_for(result, args.fail_on)


if __name__ == "__main__":
    raise SystemExit(main())
