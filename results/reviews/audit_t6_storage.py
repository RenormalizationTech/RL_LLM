"""Independent storage/privacy audit of a pinned software-only T6 dataset."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from cmt_rl import dataset_io
from cmt_rl.dataset_build import DatasetError


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--content-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = dataset_io.load_software_dataset(
        args.dataset, expected_content_sha256=args.content_sha256
    )
    cases = []
    original_open = Path.open
    permitted = {
        "COMPLETE.json",
        "content_manifest.json",
        "execution.json",
        "public_ml_model_selection.jsonl",
    }
    dataset_files = set(dataset_io.ALL_FILES)
    opened = []

    def guarded_open(path, *positional, **kwargs):
        if path.name in dataset_files:
            assert path.name in permitted, f"Private or unselected content read: {path.name}"
            opened.append(path.name)
        return original_open(path, *positional, **kwargs)

    with (
        patch.object(Path, "open", guarded_open),
        patch.object(
            dataset_io, "certify", side_effect=AssertionError("Policy loader used an oracle")
        ),
    ):
        rows = dataset_io.load_software_policy_examples(
            args.dataset,
            expected_content_sha256=args.content_sha256,
            partition="ml_development",
            role="model_selection",
        )
    assert len(rows) == 6
    assert all(set(row.model_dump()) == {"example_id", "prompt"} for row in rows)
    cases.append("policy_reads_only_selected_public_view_without_oracle")

    def rejected(root, digest, *, full=False, **selection):
        try:
            if full:
                dataset_io.load_software_dataset(root, expected_content_sha256=digest)
            else:
                dataset_io.load_software_policy_examples(
                    root,
                    expected_content_sha256=digest,
                    **(selection or {"partition": "ml_development", "role": "model_selection"}),
                )
        except DatasetError:
            return
        raise AssertionError("Invalid dataset/selection accepted")

    rejected(args.dataset, "0" * 64)
    cases.append("wrong_manifest_pin_rejected")
    for selection in (
        {"partition": "ml_development"},
        {"partition": "ml_development", "role": "unknown"},
        {"partition": "train", "role": "model_selection"},
        {"partition": "unknown"},
    ):
        rejected(args.dataset, args.content_sha256, **selection)
    cases.append("ambiguous_or_foreign_partition_role_rejected")
    try:
        dataset_io.load_ml_development(
            args.dataset, expected_content_sha256=args.content_sha256, role="model_selection"
        )
    except DatasetError:
        pass
    else:
        raise AssertionError("Software pilot accepted as ML development")
    cases.append("software_pilot_cannot_be_used_for_T7")

    with tempfile.TemporaryDirectory(prefix="t6-storage-audit-") as temporary:
        root = Path(temporary)

        def fresh(name):
            target = root / name
            shutil.copytree(args.dataset, target)
            return target

        corrupted = fresh("private-corruption")
        (corrupted / "private.jsonl").write_bytes(b"PRIVATE_SENTINEL_INVALID_JSON\n")
        independent = dataset_io.load_software_policy_examples(
            corrupted,
            expected_content_sha256=args.content_sha256,
            partition="ml_development",
            role="model_selection",
        )
        assert independent == rows
        rejected(corrupted, args.content_sha256, full=True)
        cases.append("private_corruption_does_not_enter_policy_but_full_audit_rejects")

        for name, mutate in (
            ("missing-marker", lambda p: (p / "COMPLETE.json").unlink()),
            ("extra-file", lambda p: (p / "unexpected").write_text("extra")),
            (
                "selected-view-tamper",
                lambda p: (p / "public_ml_model_selection.jsonl").write_text("{}\n"),
            ),
            ("execution-tamper", lambda p: (p / "execution.json").write_text("{}\n")),
        ):
            target = fresh(name)
            mutate(target)
            rejected(target, args.content_sha256)
            cases.append(name + "_rejected")

        for name, field, value in (
            ("private-field", "private_reference", "SECRET_SENTINEL"),
            ("prompt-injection", "prompt", rows[0].prompt + "\nSECRET_SENTINEL"),
        ):
            target = fresh(name)
            view = target / "public_ml_model_selection.jsonl"
            contents = [json.loads(line) for line in view.read_text().splitlines()]
            contents[0][field] = value
            view.write_bytes(b"".join(canonical(item) for item in contents))
            manifest_path = target / "content_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            for entry in manifest["files"]:
                if entry["path"] == view.name:
                    entry["sha256"] = sha(view.read_bytes())
            manifest_path.write_bytes(canonical(manifest))
            pin = sha(manifest_path.read_bytes())
            marker_path = target / "COMPLETE.json"
            marker = json.loads(marker_path.read_text())
            marker["content_sha256"] = pin
            marker_path.write_bytes(canonical(marker))
            rejected(target, pin)
            cases.append(name + "_rejected_even_with_updated_hashes")

    record = {
        "schema_version": 1,
        "scope": "T6 software-only storage/privacy audit, not model evaluation",
        "dataset": str(args.dataset),
        "content_sha256": args.content_sha256,
        "rows": len(dataset.public),
        "policy_model_selection_rows": len(rows),
        "policy_content_files_opened": sorted(set(opened)),
        "cases_passed": cases,
        "sources": {
            str(path): sha(path.read_bytes())
            for path in (
                Path(__file__),
                Path(dataset_io.__file__),
                Path("src/cmt_rl/dataset_protocol.py"),
            )
        },
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
    print(f"T6 storage/privacy audit passed {len(cases)} case groups")


if __name__ == "__main__":
    main()
