"""Independently audit selected-role public/reference access on T6 software data."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from cmt_rl import dataset_keys
from cmt_rl import dataset_sealed as storage
from cmt_rl.dataset_build import DatasetError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--content-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    options = {
        "expected_content_sha256": args.content_sha256,
        "expected_purpose": "software_validation",
    }
    audited = storage.audit_stage_b(args.dataset, **options)
    selected = {"partition": "ml_development", "role": "model_selection"}
    expected_ids = [
        a.example_id
        for a in audited.manifest.assignments
        if a.partition == "ml_development" and a.development_role == "model_selection"
    ]
    original_open = Path.open
    metadata = {"COMPLETE.json", "content_manifest.json", "execution.json"}
    view = "public_ml_model_selection.jsonl"
    private_view = "private_ml_model_selection.jsonl"
    opened_public, opened_reference = set(), set()

    def guard(allowed, observed):
        def open_file(path, *positional, **kwargs):
            if path.parent.resolve() == args.dataset.resolve():
                assert path.name in allowed, f"Unselected/private file opened: {path.name}"
                observed.add(path.name)
            return original_open(path, *positional, **kwargs)

        return open_file

    with (
        patch.object(Path, "open", guard(metadata | {view}, opened_public)),
        patch.object(storage, "certify", side_effect=AssertionError("Public oracle access")),
        patch.object(
            dataset_keys,
            "operator_reference",
            side_effect=AssertionError("Public reference derivation"),
        ),
    ):
        public = storage.load_policy_examples(args.dataset, **options, **selected)
    assert [row.example_id for row in public] == expected_ids
    assert all(set(row.model_dump()) == {"example_id", "prompt"} for row in public)
    with (
        patch.object(Path, "open", guard(metadata | {view, private_view}, opened_reference)),
        patch.object(storage, "certify", side_effect=AssertionError("Whole-dataset oracle access")),
    ):
        references = storage.load_reference_examples(args.dataset, **options, **selected)
    assert [row.public.example_id for row in references] == expected_ids
    assert all(row.private.assignment.development_role == "model_selection" for row in references)
    checks = [
        "public_selected_view_only_no_private_or_reference_derivation",
        "reference_loader_selected_pair_only_without_full_oracle_audit",
    ]

    def rejected(call):
        try:
            call()
        except DatasetError:
            return
        raise AssertionError("An invalid stage/role/data selection was accepted")

    rejected(
        lambda: storage.load_policy_examples(
            args.dataset, expected_content_sha256=args.content_sha256, **selected
        )
    )
    rejected(
        lambda: storage.load_ml_development(
            args.dataset, expected_content_sha256=args.content_sha256, role="model_selection"
        )
    )
    checks.append("software_artifact_rejected_by_default_ML_and_T7_paths")
    for choice in (
        {"partition": "ml_development"},
        {"partition": "train", "role": "model_selection"},
        {"partition": "ml_development", "role": "foreign"},
    ):
        rejected(
            lambda choice=choice: storage.load_policy_examples(args.dataset, **options, **choice)
        )
    checks.append("ambiguous_or_foreign_role_rejected")

    with tempfile.TemporaryDirectory(prefix="rl-llm-t6b-access-") as temporary:
        root = Path(temporary) / "copy"
        shutil.copytree(args.dataset, root)
        (root / "private_structural_test.jsonl").write_bytes(b"UNSELECTED_PRIVATE_SENTINEL\n")
        assert storage.load_policy_examples(root, **options, **selected) == public
        assert storage.load_reference_examples(root, **options, **selected) == references
        rejected(lambda: storage.audit_stage_b(root, **options))
        checks.append("unselected_test_reference_does_not_enter_selected_loaders")
        (root / private_view).write_bytes(b"SELECTED_PRIVATE_SENTINEL\n")
        assert storage.load_policy_examples(root, **options, **selected) == public
        rejected(lambda: storage.load_reference_examples(root, **options, **selected))
        checks.append("public_path_independent_of_selected_reference_content")
        (root / "COMPLETE.json").unlink()
        rejected(lambda: storage.load_policy_examples(root, **options, **selected))
        checks.append("incomplete_publication_rejected")

    record = {
        "schema_version": 1,
        "scope": "T6 stage-B software-only access audit; no ML generation or evaluation",
        "content_sha256": args.content_sha256,
        "software_rows": len(audited.public),
        "selected_model_selection_rows": len(public),
        "public_files_opened": sorted(opened_public),
        "reference_files_opened": sorted(opened_reference),
        "checks_passed": checks,
        "new_physics_groups_created": False,
        "source_hashes": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(storage.__file__))
        },
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
    print(f"Stage-B access audit passed {len(checks)} case groups")


if __name__ == "__main__":
    main()
