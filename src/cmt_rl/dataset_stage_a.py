"""CLI for a small software-only dataset protocol pilot. No sealed-data mode."""

import argparse
import sys
from pathlib import Path

from cmt_rl.dataset_build import ShortfallError, build_product
from cmt_rl.dataset_io import load_registry, load_software_dataset, publish_software_dataset
from cmt_rl.dataset_protocol import BuildConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shortfall-report", type=Path)
    parser.add_argument("--inspection-output", type=Path)
    args = parser.parse_args()
    config = BuildConfig.load(args.config)
    registry = load_registry(args.exclusions, config.exclusion_registry_sha256)
    inspection = args.inspection_output or args.output.with_name(
        args.output.name + ".inspected.json"
    )
    if args.output.exists() or inspection.exists():
        raise FileExistsError("Output/inspection paths must be fresh")
    try:
        product = build_product(
            config, registry, workers=args.workers, inspection_output=inspection
        )
    except ShortfallError as exc:
        if args.shortfall_report:
            with args.shortfall_report.open("x", encoding="utf-8") as stream:
                stream.write(exc.report.model_dump_json(indent=2) + "\n")
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
    publication = publish_software_dataset(
        args.output, config, registry, product, workers=args.workers
    )
    dataset = load_software_dataset(args.output, expected_content_sha256=publication.content_sha256)
    print(
        f"software_validation rows={len(dataset.public)} "
        f"content_sha256={publication.content_sha256}"
    )


if __name__ == "__main__":
    main()
