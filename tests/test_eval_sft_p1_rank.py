import hashlib
import json
from pathlib import Path

import pytest

from tools.eval_sft_p1_rank import holdout_guard


def _write(path: Path, value: object) -> str:
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_heldout_requires_pinned_final_rank_reports_and_loads_expected_loss(tmp_path: Path) -> None:
    arms = {}
    for rank in (8, 32):
        adapter = tmp_path / f"rank{rank}" / "adapter"
        adapter.mkdir(parents=True)
        files = {"adapter_config.json": _write(adapter / "adapter_config.json", {"r": rank})}
        report = {
            "lora": {"r": rank},
            "passes": 1,
            "selection": "fixed_final_step",
            "updates": 96,
            "adapter_files": files,
            "validation": {"before": {"mean_nll": 1.0}, "after": {"mean_nll": 1 / rank}},
        }
        arms[str(rank)] = {
            "path": str(adapter),
            "files_sha256": files,
            "training_report_sha256": _write(adapter.parent / "report.json", report),
        }
    selection = tmp_path / "selection.json"
    pin = _write(selection, {"dataset_sha256": "dataset-pin", "ranks": arms})
    assert holdout_guard(selection, pin, "dataset-pin", None) == 1.0
    assert holdout_guard(selection, pin, "dataset-pin", tmp_path / "rank32" / "adapter") == 1 / 32
    with pytest.raises(ValueError, match="outside the frozen"):
        holdout_guard(selection, pin, "dataset-pin", tmp_path / "foreign")
    selection.write_bytes(selection.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        holdout_guard(selection, pin, "dataset-pin", None)
