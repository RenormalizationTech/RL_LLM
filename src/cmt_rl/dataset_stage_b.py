"""Prepare a stage-B freeze or explicitly generate from a reviewed frozen config."""

import argparse
from pathlib import Path

from cmt_rl.dataset_io import _hash, load_registry
from cmt_rl.dataset_sealed import build_stage_b, publish_stage_b
from cmt_rl.dataset_sealed_freeze import freeze_stage_b_exclusions
from cmt_rl.dataset_sealed_protocol import ExclusionFreeze, StageBConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze")
    freeze_parser.add_argument("--base", type=Path, required=True)
    freeze_parser.add_argument("--registry-output", type=Path, required=True)
    freeze_parser.add_argument("--freeze-output", type=Path, required=True)
    freeze_parser.add_argument("--config-output", type=Path, required=True)
    freeze_parser.add_argument("--inspection", type=Path, action="append", default=[])
    generate_parser = commands.add_parser("generate")
    generate_parser.add_argument("--config", type=Path, required=True)
    generate_parser.add_argument("--exclusions", type=Path, required=True)
    generate_parser.add_argument("--freeze", type=Path, required=True)
    generate_parser.add_argument("--output", type=Path, required=True)
    generate_parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.command == "freeze":
        config = freeze_stage_b_exclusions(
            base=args.base,
            registry_output=args.registry_output,
            freeze_output=args.freeze_output,
            config_output=args.config_output,
            extra_inspections=tuple(args.inspection),
        )
        print(f"Frozen configuration only; seed={config.seed}; no candidates generated")
        return
    config = StageBConfig.load(args.config)
    raw = args.freeze.read_bytes()
    if _hash(raw) != config.exclusion_freeze_sha256:
        raise ValueError("Freeze file bytes do not match config pin")
    freeze = ExclusionFreeze.from_json(raw.decode())
    registry = load_registry(args.exclusions, config.exclusion_registry_sha256)
    inspection = args.output.with_name(args.output.name + ".inspected.json")
    if args.output.exists() or inspection.exists():
        raise FileExistsError("Production/inspection paths must be fresh; no refills")
    product = build_stage_b(
        config, registry, freeze=freeze, workers=args.workers, inspection_output=inspection
    )
    publication = publish_stage_b(
        args.output, config, registry, product, freeze=freeze, workers=args.workers
    )
    print(
        f"purpose={config.stage} rows={len(product.public)} "
        f"content_sha256={publication.content_sha256}"
    )


if __name__ == "__main__":
    main()
