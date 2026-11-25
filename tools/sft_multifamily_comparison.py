"""Train the gated two-family adapter and measure paired held-out target loss."""

import argparse
import os
from pathlib import Path

from tools import sft_14b_smoke as smoke
from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_p1_exposure import _check_device
from tools.sft_p1_rank import _read_manifest, _train, _validation_loss


def run(args):
    root = args.root
    protocol = _read_pinned(root / "protocol.json", args.protocol_sha256)
    pins = protocol["files_sha256"]
    data = _read_pinned(root / "screen.json", pins["screen.json"])
    results = _read_pinned(root / "screen-base/rows.json", args.screen_sha256)
    expected = {r["group_id"]: r["family"] for r in data}
    if (
        len(results) != 16
        or len(expected) != 16
        or {r["group_id"]: r["family"] for r in results} != expected
        or any(
            type(r["exact"]) is not bool or r["status"] not in {"correct", "incorrect", "invalid"}
            for r in results
        )
    ):
        raise ValueError("Incomplete headroom screen")
    if all(
        sum(r["exact"] for r in results if r["family"] == family) > 6
        for family in ("normal_order", "sw")
    ):
        raise ValueError("Training gate closed")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the selected GPU UUID")
    _check_device(args.gpu)
    snapshot = smoke._snapshot(args.snapshot)

    def manifest(split):
        name = f"{split}-tokens.json"
        return _read_manifest(
            root / name, pins[name], partition="train" if split == "train" else "validation"
        )

    if args.stage == "train":
        _train(snapshot, root / "training", manifest("train"), manifest("validation"), rank=8)
        return

    from peft import PeftModel

    report = _read_pinned(root / "training/report.json", args.training_sha256)
    adapter = root / "training/adapter"
    for name, pin in report["adapter_files"].items():
        if smoke._digest(adapter / name) != pin:
            raise ValueError("Adapter digest mismatch")
    torch, _ = smoke._runtime()
    model = smoke._base(torch, snapshot).eval()
    test = manifest("test")
    losses = {}
    for arm in ("base", "sft"):
        if arm == "sft":
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
        losses[arm] = {
            row.group_id: _validation_loss(torch, model, (row,))["mean_nll"] for row in test.rows
        }
    _write(root / "test-loss.json", losses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "loss"))
    for flag in ("protocol-sha256", "screen-sha256", "gpu"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--training-sha256")
    for flag in ("root", "snapshot"):
        parser.add_argument("--" + flag, required=True, type=Path)
    run(parser.parse_args())
