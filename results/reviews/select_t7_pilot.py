"""Freeze the prespecified model-selection pilot without model/reference access."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from cmt_rl import dataset_keys
from cmt_rl import dataset_sealed as storage
from cmt_rl.dataset_keys import canonical_json


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--content-sha256", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--public-output", type=Path, required=True)
    parser.add_argument("--record-output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    assert not args.public_output.exists() and not args.record_output.exists()
    spec = protocol["selection"]
    assert spec["partition"] == "ml_development" and spec["role"] == "model_selection"
    seed = spec["seed"]
    original_open = Path.open
    permitted = {
        "COMPLETE.json",
        "execution.json",
        "content_manifest.json",
        "public_ml_model_selection.jsonl",
    }

    def guarded(path, *positional, **kwargs):
        if path.parent.resolve() == args.dataset.resolve():
            assert path.name in permitted, f"Forbidden view read: {path.name}"
        return original_open(path, *positional, **kwargs)

    with (
        patch.object(Path, "open", guarded),
        patch.object(storage, "certify", side_effect=AssertionError("Reference access")),
        patch.object(
            dataset_keys, "operator_reference", side_effect=AssertionError("Answer derivation")
        ),
    ):
        manifest = storage._header(args.dataset, args.content_sha256, "sealed_ml")
        name, assignments = storage._selection(manifest, "ml_development", "model_selection")
        public = storage._public(args.dataset, manifest, name, assignments)
    by_id = {row.example_id: row for row in public}
    entries = []
    for assignment in assignments:
        problem = by_id[assignment.example_id].problem
        stratum = (
            assignment.predicate
            if assignment.family == "p1"
            else f"sw_d{problem.dimension}"
            if assignment.family == "sw"
            else "normal_order"
        )
        entries.append((assignment, stratum))
    requirements = {
        "p1_d2": 3,
        "p1_d3_extreme": 3,
        "p1_d3_interior": 3,
        "p1_d4_extreme": 3,
        "sw_d3": 6,
        "sw_d4": 6,
        "normal_order": 8,
    }
    selected = []
    available = Counter(stratum for _, stratum in entries)
    for stratum, count in requirements.items():
        eligible = [(a, s) for a, s in entries if s == stratum]
        eligible.sort(
            key=lambda item: digest(
                [spec["selection_version"], seed, item[0].family, item[0].leakage_group_id]
            )
        )
        if len(eligible) < count:
            raise ValueError(f"Prespecified pilot stratum shortfall: {stratum}")
        selected.extend(eligible[:count])
    selected.sort(key=lambda item: item[0].example_id)
    assert len(selected) == len({a.leakage_group_id for a, _ in selected}) == 32
    records = []
    payload = bytearray()
    for assignment, stratum in selected:
        row = by_id[assignment.example_id]
        payload.extend((canonical_json(row.model_dump(mode="json")) + "\n").encode())
        sampling = {}
        for config in protocol["configurations"]:
            sampling[config["id"]] = [
                int(
                    digest(
                        ["t7-sampling-v1", config["id"], seed, assignment.leakage_group_id, index]
                    )[:8],
                    16,
                )
                for index in range(4)
            ]
        records.append(
            {
                "example_id": row.example_id,
                "leakage_group_id": assignment.leakage_group_id,
                "family": assignment.family,
                "stratum": stratum,
                "prompt_sha256": hashlib.sha256(row.prompt.encode()).hexdigest(),
                "sampling_seeds": sampling,
            }
        )
    report = {
        "schema_version": 1,
        "status": "frozen before model generation",
        "dataset_content_sha256": args.content_sha256,
        "partition": "ml_development",
        "role": "model_selection",
        "selection_seed": seed,
        "selection_version": spec["selection_version"],
        "sampling_seed_mapping": "first four SHA256 digest bytes, big-endian uint32",
        "available_model_selection_strata": dict(available),
        "selected_strata": requirements,
        "public_rows_sha256": hashlib.sha256(payload).hexdigest(),
        "entries": records,
        "public_only_no_reference_or_model_access": True,
        "sources": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), args.protocol, Path(storage.__file__))
        },
    }
    args.public_output.parent.mkdir(parents=True, exist_ok=True)
    with args.public_output.open("xb") as stream:
        stream.write(payload)
    with args.record_output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print("Frozen32 model-selection groups and256 sampling seeds; no model/reference access")


if __name__ == "__main__":
    main()
