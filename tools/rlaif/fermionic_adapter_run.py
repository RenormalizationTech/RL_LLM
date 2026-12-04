"""Train a bounded physics adapter and capture and score a paired holdout.

Only train reads the released AI keys. Both capture arms consume public prompts
and commit their receipts before score opens the exact holdout references.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import random
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from cmt_rl.judge_contracts import decode_json, sha256
from tools.rlaif.answer_key_campaign import GPU, PublicTask
from tools.rlaif.answer_key_rewards import AnswerKeyBatch, AnswerKeyUpdate, reward_group
from tools.rlaif.canonical_tasks import final_answer
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import Position, Slot, canonical, digest, file_sha

VERSION = "fermionic-adapter-24-v1"
WARM_VERSION = "fermionic-adapter-warm-v1"
SFT_EXPORT_VERSION = "fermionic-sft-export-v1"
MODEL_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
PRE_WARM_RUNNER_SHA256 = "e58753763f8c71895929134dfa71ebc3e52db7cce6b9b2543d6abbed07dd1ed6"
BRANCH = "rlaif_fermionic_adapter_run"
FAMILY = "fermionic_normal_order_length4"
MAX_UPDATES = 24
WARM_MAX_UPDATES = 8
MAX_EPOCHS = 2
GROUPS = DRAWS = 4
MIN_PARSED = 12
MIN_MIXED = 1
HOLDOUT_CASES = 48
HOLDOUT_DRAWS = 8
BOOTSTRAP_REPS = 10_000
SIGN_FLIP_REPS = 100_000
MAX_KL = 0.1

INPUTS = {
    "training_public_sha256": "training/public.json",
    "training_keys_sha256": "training/keys.json",
    "holdout_public_sha256": "holdout/public.json",
    "holdout_reference_sha256": "holdout/reference.json",
}
SFT_FILES = {
    "adapter_config_sha256": "adapter_config.json",
    "adapter_model_sha256": "adapter_model.safetensors",
    "provenance_sha256": "provenance.json",
}
SFT_ADAPTER_HASHES = ("adapter_config_sha256", "adapter_model_sha256", "native_adapter_sha256")
SFT_PROVENANCE_HASHES = (
    "training_manifest_sha256",
    "trainer_source_sha256",
    "trainer_report_sha256",
)
SEEDS = (
    "training_order_seed",
    "training_generation_seed",
    "holdout_generation_seed",
    "statistics_seed",
)
CHECKPOINT_FILES = {"adapter.safetensors", "optimizer.pt", "rng.safetensors", "rng.json"}
ACTION_ORDER = (
    "zero_grad_before",
    "16_manual_B1_backwards_complete",
    "outer_gradient_mean_once",
    "clip_after_mean",
    "AdamW_step",
    "zero_grad_after",
)


def _read(path: Path) -> Any:
    return decode_json(path.read_bytes())


def _is_sha(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(path: Path, raw: bytes) -> None:
    """Publish a complete immutable receipt, including the optimizer claim."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-") as temp:
        temp.write(raw)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)
        _sync_directory(path.parent)


def _write(path: Path, value: object) -> None:
    _publish(path, canonical(value))


def _match_or_write(path: Path, value: object) -> None:
    expected = canonical(value)
    if path.exists():
        if path.read_bytes() != expected:
            raise ValueError(f"Frozen evidence changed at {path}")
    else:
        _publish(path, expected)


def _directory(path: Path) -> None:
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        if not path.is_dir():
            raise
    else:
        _sync_directory(path.parent)
    if path.resolve() != path:
        raise ValueError(f"Use a local nonsymlink output directory at {path}")


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    _directory(path)
    with (path / ".lock").open("ab") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another invocation owns {path}") from exc
        yield


def _generation_open(campaign: Campaign) -> None:
    if (
        campaign.version == WARM_VERSION
        and (campaign.root / "evaluation/closed-without-grpo.json").exists()
    ):
        raise ValueError("This warm campaign was closed before GRPO holdout completion")


@dataclass(frozen=True)
class Campaign:
    root: Path
    protocol: dict[str, Any]
    protocol_sha256: str

    @classmethod
    def load(cls, root: Path) -> Campaign:
        root = root.resolve(strict=True)
        path = root / "protocol.json"
        if path.resolve() != path:
            raise ValueError("Use a nonsymlink campaign protocol")
        raw = path.read_bytes()
        protocol = decode_json(raw)
        if not isinstance(protocol, dict) or protocol.get("version") not in (VERSION, WARM_VERSION):
            raise ValueError(f"Expected protocol {VERSION} or {WARM_VERSION}")
        warm = protocol["version"] == WARM_VERSION
        if warm:
            _check_warm_binding(protocol.get("warm_start"))
            if type(protocol.get("include_original_arm", False)) is not bool:
                raise ValueError("include_original_arm must be a boolean")
            if type(protocol.get("student_signal_passed", True)) is not bool:
                raise ValueError("student_signal_passed must be a boolean")
            if protocol.get("initial_original_adapter_sha256", runtime.INITIAL) != runtime.INITIAL:
                raise ValueError("Original policy must be the pinned untrained native adapter")
        elif {"warm_start", "include_original_arm"} & protocol.keys():
            raise ValueError(f"Warm start requires protocol {WARM_VERSION}")
        for field in INPUTS:
            if not _is_sha(protocol.get(field)):
                raise ValueError(f"Missing frozen SHA-256 {field}")
        for field in SEEDS:
            value = protocol.get(field)
            if type(value) is not int or not 0 <= value < 2**63:
                raise ValueError(f"Expected an unsigned 63-bit integer for {field}")
        for field, minimum, maximum in (
            ("max_updates", 1, WARM_MAX_UPDATES if warm else MAX_UPDATES),
            ("training_epochs", 1, MAX_EPOCHS),
            ("holdout_count", 1 if warm else HOLDOUT_CASES, HOLDOUT_CASES),
            ("holdout_draws", 1 if warm else HOLDOUT_DRAWS, HOLDOUT_DRAWS),
        ):
            value = protocol.get(field)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{field} must be between {minimum} and {maximum}")
        for field, fixed in (
            ("groups_per_update", GROUPS),
            ("rollouts_per_group", DRAWS),
            ("minimum_parseable_per_update", MIN_PARSED),
            ("minimum_correctness_mixed_per_update", MIN_MIXED),
            ("max_post_update_kl", MAX_KL),
            ("lora_rank", 8),
            ("lora_alpha", 16),
        ):
            if type(protocol.get(field)) is not type(fixed) or protocol[field] != fixed:
                raise ValueError(f"{field} must be {fixed}")
        return cls(root, protocol, sha256(raw))

    @property
    def version(self) -> str:
        return str(self.protocol["version"])

    @property
    def initial_adapter(self) -> str:
        if self.version == WARM_VERSION:
            return str(self.protocol["warm_start"]["native_adapter_sha256"])
        return runtime.INITIAL

    def reference_binding(self) -> dict[str, Any]:
        if self.version == WARM_VERSION:
            return {"warm_start": self.protocol["warm_start"], "kl_reference": "frozen_sft_start"}
        return {}

    def frozen(self, field: str) -> Any:
        path = self.root / INPUTS[field]
        # The role boundary also applies to the final reader reached through a symlink.
        if path.resolve() != path:
            raise ValueError(f"Frozen input {path} must be a nonsymlink path")
        raw = path.read_bytes()
        if sha256(raw) != self.protocol[field]:
            raise ValueError(f"Frozen input hash mismatch for {field}")
        return decode_json(raw)


def _check_warm_binding(binding: Any) -> None:
    if (
        not isinstance(binding, dict)
        or binding.keys() != {"directory", *SFT_FILES, "native_adapter_sha256"}
        or not all(_is_sha(binding[key]) for key in (*SFT_FILES, "native_adapter_sha256"))
        or binding["native_adapter_sha256"] == runtime.INITIAL
    ):
        raise ValueError("Require the complete frozen SFT adapter and provenance binding")
    relative = binding["directory"]
    if (
        type(relative) is not str
        or not relative
        or any(part in ("", ".", "..") for part in relative.split("/"))
        or relative.split("/", 1)[0] in {"holdout", "training", "evaluation", "student-training"}
    ):
        raise ValueError("SFT export requires a separate campaign-relative directory")


def _checked_file(path: Path, expected: str | None = None) -> bytes:
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Require a local nonsymlink export file at {path}")
    raw = path.read_bytes()
    if expected is not None and sha256(raw) != expected:
        raise ValueError(f"SFT export file hash mismatch for {path.name}")
    return raw


def _check_peft_config(raw: bytes) -> None:
    config = decode_json(raw)
    pinned = _read(runtime.INITIAL_DIR / "adapter_config.json")
    required = {"peft_type", "task_type", "r", "lora_alpha", "lora_dropout", "bias"}
    metadata = {
        "base_model_name_or_path",
        "revision",
        "inference_mode",
        "peft_version",
        "target_modules",
    }
    if (
        not isinstance(config, dict)
        or not required <= config.keys()
        or config.get("base_model_name_or_path")
        not in ("Qwen/Qwen3-14B", pinned["base_model_name_or_path"])
        or config.get("revision") not in (None, MODEL_REVISION)
        or not isinstance(config.get("target_modules"), list)
        or sorted(map(str, config["target_modules"])) != sorted(pinned["target_modules"])
        or any(
            key not in pinned
            or config[key] != pinned[key]
            or type(config[key]) is not type(pinned[key])
            for key in config.keys() - metadata
        )
    ):
        raise ValueError("SFT PEFT config must match the pinned Qwen3-14B rank-8 alpha-16 LoRA")


def _warm_tensor_hashes(
    directory: Path, binding: dict[str, Any] | None = None
) -> tuple[dict[str, str], dict[str, Any]]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load

    from tools.student_rl14b.state import tensor_hash

    directory = directory.absolute()
    expected = binding or {}
    config = _checked_file(
        directory / SFT_FILES["adapter_config_sha256"], expected.get("adapter_config_sha256")
    )
    _check_peft_config(config)
    weights = _checked_file(
        directory / SFT_FILES["adapter_model_sha256"], expected.get("adapter_model_sha256")
    )
    saved = load(weights)
    native = {}
    with safe_open(
        runtime.INITIAL_DIR / SFT_FILES["adapter_model_sha256"], framework="pt", device="cpu"
    ) as pinned:
        if sorted(saved) != pinned.keys() or len(saved) != 320:
            raise ValueError("SFT PEFT export must contain the exact 320 pinned LoRA tensors")
        for name, tensor in saved.items():
            if (
                tensor.dtype != torch.float32
                or list(tensor.shape) != pinned.get_slice(name).get_shape()
                or not bool(torch.isfinite(tensor).all())
            ):
                raise ValueError(f"SFT tensor is not finite FP32 with native shape: {name}")
            native[name.removesuffix(".weight") + ".default.weight"] = tensor
    if not any(bool(t.count_nonzero()) for name, t in native.items() if ".lora_B." in name):
        raise ValueError("SFT adapter still has zero LoRA B weights")
    hashes = {
        "adapter_config_sha256": sha256(config),
        "adapter_model_sha256": sha256(weights),
        "native_adapter_sha256": tensor_hash(native),
    }
    if binding is not None and any(binding[field] != value for field, value in hashes.items()):
        raise ValueError("SFT native adapter hash mismatch")
    return hashes, native


def _warm_export(campaign: Campaign, *, tensors: bool) -> dict[str, Any] | None:
    if campaign.version == VERSION:
        return None
    binding = campaign.protocol["warm_start"]
    directory = campaign.root / binding["directory"]
    receipt = decode_json(
        _checked_file(directory / SFT_FILES["provenance_sha256"], binding["provenance_sha256"])
    )
    if (
        not isinstance(receipt, dict)
        or receipt.get("version") != SFT_EXPORT_VERSION
        or receipt.get("model_revision") != MODEL_REVISION
        or receipt.get("tokenizer_revision") != MODEL_REVISION
        or type(receipt.get("optimizer_updates")) is not int
        or receipt["optimizer_updates"] <= 0
        or any(not _is_sha(receipt.get(field)) for field in SFT_PROVENANCE_HASHES)
        or any(receipt.get(field) != binding[field] for field in SFT_ADAPTER_HASHES)
    ):
        raise ValueError(
            "SFT provenance must attest to a completed local SFT export of these weights"
        )
    if tensors:
        return _warm_tensor_hashes(directory, binding)[1]
    _check_peft_config(
        _checked_file(
            directory / SFT_FILES["adapter_config_sha256"], binding["adapter_config_sha256"]
        )
    )
    _checked_file(directory / SFT_FILES["adapter_model_sha256"], binding["adapter_model_sha256"])
    return None


def _tasks(raw: object) -> dict[str, PublicTask]:
    if not isinstance(raw, list):
        raise ValueError("Expected a list of public tasks")
    tasks = {}
    prompts = set()
    for row in raw:
        if (
            not isinstance(row, dict)
            or set(row) != {"case_id", "prompt"}
            or not all(type(row[k]) is str and row[k].strip() for k in row)
            or row["case_id"] in tasks
            or row["prompt"] in prompts
        ):
            raise ValueError("Malformed or duplicate public task")
        task = PublicTask(**row)
        tasks[task.case_id] = task
        prompts.add(task.prompt)
    return tasks


def _rational(value: object) -> Fraction:
    if type(value) is not str or re.fullmatch(r"[+-]?\d+(?:/[+-]?\d+)?", value) is None:
        raise ValueError("Expected an exact rational string")
    numerator, separator, denominator = value.partition("/")
    try:
        return Fraction(int(numerator), int(denominator) if separator else 1)
    except ZeroDivisionError as exc:
        raise ValueError("Zero denominator in a frozen rational") from exc


def _training_data(campaign: Campaign) -> tuple[dict[str, PublicTask], dict[str, Any]]:
    public = _tasks(campaign.frozen("training_public_sha256"))
    keys = campaign.frozen("training_keys_sha256")
    if not isinstance(keys, dict) or not keys.keys() <= public.keys():
        raise ValueError("Training keys must belong to frozen public problems")
    for record in keys.values():
        if not isinstance(record, dict) or "key" not in record:
            raise ValueError("Require a released AI-key record")
        _rational(record["key"])
    return public, keys


def _holdout(campaign: Campaign) -> list[PublicTask]:
    public = _tasks(campaign.frozen("holdout_public_sha256"))
    count = campaign.protocol["holdout_count"]
    if len(public) != count:
        raise ValueError(f"Require {count} distinct holdout problems")
    return list(public.values())


def _seed(namespace: str, base: int, *position: int, version: str = VERSION) -> int:
    return int(digest([version, namespace, base, *position])[:16], 16) & (2**63 - 1)


def _holdout_seed(campaign: Campaign, index: int) -> int:
    return _seed(
        "holdout", campaign.protocol["holdout_generation_seed"], index, version=campaign.version
    )


def _schedule(
    campaign: Campaign, keys: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[list[str]]]:
    attempts: list[dict[str, Any]] = []
    dropped = []
    for epoch in range(campaign.protocol["training_epochs"]):
        order = sorted(
            keys,
            key=lambda case: (
                digest(
                    [
                        campaign.version,
                        "order",
                        campaign.protocol["training_order_seed"],
                        epoch,
                        case,
                    ]
                ),
                case,
            ),
        )
        included = len(order) // GROUPS * GROUPS
        for i in range(0, included, GROUPS):
            attempt = len(attempts)
            attempts.append(
                {
                    "epoch": epoch,
                    "cases": order[i : i + GROUPS],
                    "seeds": [
                        _seed(
                            "train",
                            campaign.protocol["training_generation_seed"],
                            attempt,
                            j,
                            version=campaign.version,
                        )
                        for j in range(GROUPS)
                    ],
                }
            )
        dropped.append(order[included:])
    training_seeds = [seed for attempt in attempts for seed in attempt["seeds"]]
    count = campaign.protocol["holdout_count"]
    holdout_seeds = {_holdout_seed(campaign, i) for i in range(count)}
    if (
        len(set(training_seeds)) != len(training_seeds)
        or len(holdout_seeds) != count
        or holdout_seeds.intersection(training_seeds)
    ):
        raise ValueError("Frozen generation seed collision")
    return attempts, dropped


def _source_digest(*, pre_warm: bool = False) -> str:
    paths = [
        Path(__file__),
        *(
            runtime.ROOT / name
            for name in (
                "tools/rlaif/answer_key_student.py",
                "tools/rlaif/answer_key_rewards.py",
                "tools/rlaif/canonical_tasks.py",
                "tools/student_rl14b/contracts.py",
                "tools/student_rl14b/runtime.py",
                "tools/student_rl14b/state.py",
                "tools/student_rl14b/update.py",
                "tools/student_rl14b/smoke.py",
                "tools/student_rl14b_eval/adapter.py",
                "tools/student_feasibility/runtime_14b_r3.py",
                "tools/student_feasibility/gpu_kernel_14b.py",
                "tools/sft_p1_reserved_policy.py",
                "tools/sft_p1_thinking_budget.py",
            )
        ),
    ]
    if not pre_warm:
        paths.extend(
            runtime.ROOT / name
            for name in (
                "src/cmt_rl/judge_contracts.py",
                "tools/rlaif/answer_key_campaign.py",
                "tools/student_rl14b/rewards.py",
            )
        )
    return digest(
        {
            str(path.resolve().relative_to(runtime.ROOT)): PRE_WARM_RUNNER_SHA256
            if pre_warm and path == paths[0]
            else file_sha(path)
            for path in paths
        }
    )


def _plan_source(campaign: Campaign, path: Path) -> str:
    if campaign.version == VERSION and path.exists():
        # Existing cold campaigns bind the reviewed pre-warm runner and current dependency bytes.
        previous = _source_digest(pre_warm=True)
        if _read(path)["source_sha256"] == previous:
            return previous
    return _source_digest()


def _load_model(output: Path) -> tuple[Any, Any, Any]:
    from tools.rlaif.answer_key_student import SNAPSHOT

    if os.environ.get("CUDA_VISIBLE_DEVICES", GPU) != GPU:
        raise ValueError("The project runtime is pinned to GPU1")
    result = runtime.load_initial(
        argparse.Namespace(
            output=output,
            snapshot=SNAPSHOT,
            adapter=runtime.INITIAL_DIR,
        )
    )
    config = result[1].peft_config[result[1].active_adapter]
    if config.r != 8 or config.lora_alpha != 16 or config.lora_dropout != 0:
        raise ValueError("Expected the original untrained rank-8 alpha-16 adapter")
    return result


def _install_warm_weights(
    torch: Any, model: Any, tensors: dict[str, Any], expected: str
) -> dict[str, Any]:
    from tools.student_rl14b.state import adapter_hash

    params = {name: param for name, param in model.named_parameters() if "lora_" in name}
    if params.keys() != tensors.keys() or any(
        param.shape != tensors[name].shape or param.dtype != tensors[name].dtype
        for name, param in params.items()
    ):
        raise ValueError("SFT weights disagree with the loaded native adapter topology")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(tensors[name])
    if adapter_hash(model) != expected:
        raise ValueError("Loaded SFT adapter does not have the expected native tensor hash")
    return params


class WarmReference:
    """Keep detached SFT weights and compute the anchor once per native B1 row."""

    def __init__(self, torch: Any, model: Any, params: dict[str, Any], identity: str):
        self.torch = torch
        self.model = model
        self.params = params
        self.identity = identity
        self.weights = {name: param.detach().clone() for name, param in params.items()}

    def _inputs(self, slot: Slot) -> tuple[Any, Any, Any, Any]:
        torch = self.torch
        ids, active = slot.training_ids()
        device = next(self.model.parameters()).device
        inputs = torch.tensor([slot.prompt_ids + ids], dtype=torch.long, device=device)
        return (
            inputs,
            torch.ones_like(inputs),
            torch.tensor([ids], dtype=torch.long, device=device),
            torch.tensor([active], dtype=torch.bool, device=device),
        )

    def prepare(self, batch: AnswerKeyBatch, kernel: Any) -> dict[str, Any]:
        from tools.student_rl14b.state import tensor_hash

        if tensor_hash(self.weights) != self.identity:
            raise ValueError("Frozen SFT KL weights changed")
        head = self.model.get_output_embeddings()
        with self.torch.no_grad():
            policy = {name: param.detach().clone() for name, param in self.params.items()}
            try:
                for name, param in self.params.items():
                    param.copy_(self.weights[name])
                reference = {}
                for slot in batch.slots:
                    inputs, attention, targets, mask = self._inputs(slot)
                    hidden = kernel.aligned_hidden(
                        self.model, inputs, attention, len(slot.prompt_ids)
                    )
                    reference[slot.slot_id] = kernel.completion_logps(head, hidden, targets, mask)
            finally:
                for name, param in self.params.items():
                    param.copy_(policy[name])
        return reference

    def post_update_kl(
        self, batch: AnswerKeyBatch, kernel: Any, reference: dict[str, Any]
    ) -> float:
        self.model.eval()
        head = self.model.get_output_embeddings()
        costs = []
        with self.torch.no_grad():
            for slot in batch.slots:
                inputs, attention, targets, mask = self._inputs(slot)
                hidden = kernel.aligned_hidden(self.model, inputs, attention, len(slot.prompt_ids))
                policy = kernel.completion_logps(head, hidden, targets, mask)
                costs.append(
                    float(
                        kernel.consistency(policy, policy, reference[slot.slot_id], mask)["kl_mean"]
                    )
                )
        return sum(costs) / len(costs)


class WarmBackend:
    """Native B1 objective with a cached frozen SFT reference per rollout."""

    def __init__(
        self, anchor: WarmReference, kernel: Any, reference: dict[str, Any], *, at_start: bool
    ):
        self.anchor = anchor
        self.kernel = kernel
        self.reference = reference
        self.at_start = at_start

    def backward(self, slot: Slot, advantage: Any) -> tuple[float, float]:
        model, kernel = self.anchor.model, self.kernel
        inputs, attention, targets, mask = self.anchor._inputs(slot)
        head = model.get_output_embeddings()
        with self.anchor.torch.no_grad():
            old = kernel.completion_logps(
                head,
                kernel.aligned_hidden(model, inputs, attention, len(slot.prompt_ids)),
                targets,
                mask,
            )
        hidden = kernel.aligned_hidden(model, inputs, attention, len(slot.prompt_ids))
        loss, diag = kernel.backward_microbatch(
            hidden, head, targets, mask, old, self.reference[slot.slot_id], advantage.reshape(1)
        )
        kernel.check_consistency(diag, zero_b=self.at_start)
        return float(loss), float(diag["kl_mean"]) / 4


@dataclass(frozen=True)
class FermionicRunBatch(AnswerKeyBatch):
    def check(self) -> None:
        if (
            self.branch != BRANCH
            or not 0 <= self.update < MAX_UPDATES
            or len(self.slots) != GROUPS * DRAWS
            or re.fullmatch(r"[0-9a-f]{64}", self.policy_sha256) is None
        ):
            raise ValueError("Invalid bounded physics batch")
        if len({s.slot_id for s in self.slots}) != len(self.slots) or len(
            {s.request_id for s in self.slots}
        ) != len(self.slots):
            raise ValueError("Duplicate original slot")
        problems = set()
        for i in range(0, len(self.slots), DRAWS):
            group = self.slots[i : i + DRAWS]
            if (
                [s.sample for s in group] != list(range(DRAWS))
                or len({(s.group_id, s.problem_id, s.prompt_ids, s.seed) for s in group}) != 1
                or any(s.family != FAMILY or s.group_id != s.problem_id for s in group)
            ):
                raise ValueError("Invalid original G4")
            problems.add(group[0].problem_id)
            for slot in group:
                slot.training_ids()
        if len(problems) != GROUPS or self.persisted.read_bytes() != _batch_bytes(self):
            raise ValueError("Persisted K4G4 mismatch")
        if file_sha(self.persisted) != self.persisted_sha256:
            raise ValueError("Persisted batch hash mismatch")


def _batch_bytes(batch: AnswerKeyBatch) -> bytes:
    return canonical(
        {
            "update": batch.update,
            "branch": batch.branch,
            "policy_sha256": batch.policy_sha256,
            "slots": [asdict(slot) for slot in batch.slots],
        }
    )


def _new_rollout(
    task: PublicTask,
    tokenizer: Any,
    torch: Any,
    model: Any,
    seed: int,
    count: int,
) -> dict[str, Any]:
    from tools.rlaif.answer_key_student import sample

    prompt, draws = sample(torch, model, tokenizer, task, seed, count)
    return {
        "case_id": task.case_id,
        "prompt_sha256": sha256(task.prompt.encode()),
        "prompt_ids": list(prompt),
        "draws": [
            {
                "sample": i,
                "seed": seed,
                "completion_ids": list(ids),
                "truncated": truncated,
                "text": text,
            }
            for i, (ids, truncated, text) in enumerate(draws)
        ],
    }


def _checked_rollout(
    row: dict[str, Any],
    task: PublicTask,
    seed: int,
    count: int,
    tokenizer: Any = None,
) -> tuple[list[Slot], list[str]]:
    if (
        row["case_id"] != task.case_id
        or row["prompt_sha256"] != sha256(task.prompt.encode())
        or len(row["draws"]) != count
    ):
        raise ValueError("Rollout differs from its scheduled task")
    prompt = tuple(row["prompt_ids"])
    if tokenizer is not None:
        from tools.rlaif.answer_key_student import encode_prompt

        if prompt != encode_prompt(tokenizer, task):
            raise ValueError("Saved prompt tokens differ from the pinned render")
    slots = []
    texts = []
    for index, draw in enumerate(row["draws"]):
        if (
            type(draw["sample"]) is not int
            or draw["sample"] != index
            or type(draw["seed"]) is not int
            or draw["seed"] != seed
            or type(draw["truncated"]) is not bool
            or type(draw["text"]) is not str
        ):
            raise ValueError("Invalid rollouts or draw seed")
        slot_id = f"{task.case_id}-{seed}-{index}"
        ids = tuple(draw["completion_ids"])
        slot = Slot(
            slot_id,
            task.case_id,
            FAMILY,
            index,
            task.case_id,
            f"reply-{slot_id}",
            prompt,
            ids,
            draw["truncated"],
            seed,
        )
        slot.training_ids()
        if tokenizer is not None and draw["text"] != tokenizer.decode(
            ids if slot.truncated else ids[:-1],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ):
            raise ValueError("Saved text differs from its original completion tokens")
        slots.append(slot)
        texts.append(draw["text"])
    return slots, texts


def _rollout(
    path: Path,
    task: PublicTask,
    seed: int,
    count: int,
    torch: Any,
    model: Any,
    tokenizer: Any,
) -> tuple[list[Slot], list[str]]:
    if path.exists():
        return _checked_rollout(_read(path), task, seed, count, tokenizer)
    row = _new_rollout(task, tokenizer, torch, model, seed, count)
    result = _checked_rollout(row, task, seed, count)
    _write(path, row)
    return result


def _attempt_dir(output: Path, index: int) -> Path:
    return output / f"attempt-{index + 1:03d}"


def _claimed(folder: Path) -> bool:
    return any(
        (folder / name).exists()
        for name in ("step-claim.json", "actions.json", "checkpoint", "logits-before.f32")
    )


def _checkpoint(directory: Path, sha: str, *, verify_files: bool) -> dict[str, Any]:
    path = directory / "manifest.json"
    raw = path.read_bytes()
    if sha256(raw) != sha:
        raise ValueError("Checkpoint manifest changed")
    body = decode_json(raw)
    if (
        not isinstance(body, dict)
        or body["version"] != "student14b-minimal-state-v1"
        or set(body["files_sha256"]) != CHECKPOINT_FILES
    ):
        raise ValueError("Invalid native checkpoint inventory")
    if verify_files and any(
        file_sha(directory / name) != expected for name, expected in body["files_sha256"].items()
    ):
        raise ValueError("Checkpoint payload changed")
    return body


@dataclass
class Progress:
    attempts: int = 0
    updates: int = 0
    adapter_sha256: str = runtime.INITIAL
    last_checkpoint: dict[str, Any] | None = None


def _history(output: Path, plan: dict[str, Any]) -> Progress:
    progress = Progress(adapter_sha256=plan["initial_adapter_sha256"])
    for i, scheduled in enumerate(plan["schedule"]):
        folder = _attempt_dir(output, i)
        path = folder / "result.json"
        if not path.exists():
            break
        row = _read(path)
        if (
            row["attempt"] != i
            or row["schedule"] != scheduled
            or row["before"] != progress.adapter_sha256
            or row["updates_before"] != progress.updates
        ):
            raise ValueError("Training attempt chain changed")
        status = row["status"]
        names = {f"group-{j}.json" for j in range(GROUPS)} | {"batch.json", "rewards.json"}
        if status == "committed":
            names |= {"step-claim.json", "actions.json", "logits-before.f32", "logits-after.f32"}
        elif status != "skipped" or _claimed(folder):
            raise ValueError("Invalid completed attempt status")
        if set(row["evidence"]) != names or any(
            file_sha(folder / name) != sha for name, sha in row["evidence"].items()
        ):
            raise ValueError("Completed attempt evidence changed")
        eligible = row["parseable"] >= MIN_PARSED and row["mixed"] >= MIN_MIXED
        if (status == "committed") != eligible:
            raise ValueError("Recorded attempt decision does not match reward gates")
        if status == "committed":
            progress.updates += 1
            checkpoint = row["checkpoint"]
            if (
                progress.updates > plan["max_updates"]
                or checkpoint["attempt"] != i
                or checkpoint["updates"] != progress.updates
                or checkpoint["adapter_sha256"] == progress.adapter_sha256
                or row["logits_equal"] is not True
                or row["evidence"]["logits-before.f32"] != row["evidence"]["logits-after.f32"]
                or not math.isfinite(row["post_update_kl"])
                or row["post_update_kl"] > MAX_KL
            ):
                raise ValueError("Invalid committed native update")
            if plan["version"] == WARM_VERSION:
                reference = row["kl_reference"]
                if (
                    reference["adapter_sha256"] != plan["initial_adapter_sha256"]
                    or not _is_sha(reference["logps_sha256"])
                    or reference != _read(folder / "step-claim.json")["kl_reference"]
                ):
                    raise ValueError("Committed KL reference is not the frozen SFT start")
            body = _checkpoint(
                folder / "checkpoint", checkpoint["manifest_sha256"], verify_files=False
            )
            if (
                body["position"] != {"branch": BRANCH, "next_update": progress.updates}
                or body["bindings"] != _bindings(output, i)
                or body["adapter_sha256"] != checkpoint["adapter_sha256"]
                or body["optimizer_sha256"] != checkpoint["optimizer_sha256"]
            ):
                raise ValueError("Committed checkpoint lineage changed")
            _check_actions(
                _read(folder / "actions.json"), progress.updates - 1, row["before"], body
            )
            progress.last_checkpoint = checkpoint
            progress.adapter_sha256 = checkpoint["adapter_sha256"]
        progress.attempts += 1
    valid = {
        _attempt_dir(output, i).name
        for i in range(min(progress.attempts + 1, len(plan["schedule"])))
    }
    if any(path.name not in valid for path in output.glob("attempt-*")):
        raise ValueError("Out-of-order training attempt evidence")
    return progress


def _bindings(output: Path, attempt: int) -> dict[str, str]:
    path = _attempt_dir(output, attempt)
    return {"plan": file_sha(output / "plan.json"), "claim": file_sha(path / "step-claim.json")}


def _check_actions(
    actions: list[dict[str, Any]],
    update_index: int,
    before: str,
    manifest: dict[str, Any],
) -> None:
    if (
        tuple(row["kind"] for row in actions) != ACTION_ORDER
        or any(row["update"] != update_index or row["branch"] != BRANCH for row in actions)
        or any(row["adapter_sha256"] != before for row in actions[:4])
        or any(row["optimizer_sha256"] != actions[0]["optimizer_sha256"] for row in actions[:4])
        or any(row["adapter_sha256"] != manifest["adapter_sha256"] for row in actions[4:])
        or any(row["optimizer_sha256"] != manifest["optimizer_sha256"] for row in actions[4:])
        or actions[0]["optimizer_sha256"] == manifest["optimizer_sha256"]
    ):
        raise ValueError("Native optimizer action chain does not match the checkpoint")


def _check_optimizer_steps(opt: Any, expected: int) -> None:
    body = opt.state_dict()
    states = body["state"]
    if expected == 0:
        if states:
            raise ValueError("Fresh AdamW must have empty state")
        return
    params = {i for group in body["param_groups"] for i in group["params"]}
    if (
        not params
        or set(states) != params
        or any(row["step"].item() != expected for row in states.values())
    ):
        raise ValueError("AdamW step counters disagree with committed position")


def _perform_step(
    output: Path,
    attempt: int,
    batch: FermionicRunBatch,
    feedback: AnswerKeyUpdate,
    position: Position,
    opt: Any,
    torch: Any,
    model: Any,
    tokenizer: Any,
    probe_task: PublicTask,
    base: dict[str, Any],
    anchor: WarmReference | None = None,
) -> tuple[Any, dict[str, Any]]:
    from tools.rlaif.answer_key_student import post_update_kl, probe
    from tools.student_rl14b import state, update
    from tools.student_rl14b.smoke import base_evidence, check_base

    folder = _attempt_dir(output, attempt)
    claim = {
        "attempt": attempt,
        "update": position.next_update,
        "before": batch.policy_sha256,
        "batch_sha256": batch.persisted_sha256,
        "rewards_sha256": file_sha(folder / "rewards.json"),
    }
    backend: update.Backend
    reference = {}
    reference_evidence = {}
    kernel = None
    if anchor is not None:
        kernel = update.NativeBackend(model).kernel
        reference = anchor.prepare(batch, kernel)
        backend = WarmBackend(anchor, kernel, reference, at_start=batch.update == 0)
        reference_evidence = {
            "adapter_sha256": anchor.identity,
            "logps_sha256": state.tensor_hash(reference),
        }
        claim["kl_reference"] = reference_evidence
    _write(folder / "step-claim.json", claim)
    _sync_directory(output)
    actions: list[dict[str, Any]] = []
    try:
        if anchor is None:
            backend = update.NativeBackend(model)
        metrics = update.apply_update(
            model,
            opt,
            batch,
            feedback,
            position,
            backend,
            actions=actions,
        )
    finally:
        _write(folder / "actions.json", actions)
    after = state.adapter_hash(model)
    if (
        position.next_update != batch.update + 1
        or after == batch.policy_sha256
        or metrics.preclip_norm <= 0
    ):
        raise ArithmeticError("Native step did not move the adapter")
    _check_optimizer_steps(opt, position.next_update)
    base_check = check_base(base, base_evidence(model))
    kl = (
        post_update_kl(torch, model, batch)
        if anchor is None
        else anchor.post_update_kl(batch, kernel, reference)
    )
    if not math.isfinite(kl) or kl > MAX_KL:
        raise ArithmeticError(f"Post-update KL exceeded {MAX_KL}: {kl}")
    bindings = _bindings(output, attempt)
    path = folder / "checkpoint"
    manifest = state.save(path, model, opt, position, bindings)
    _check_actions(actions, batch.update, batch.policy_sha256, manifest)

    def checked_logits() -> bytes:
        logits = probe(torch, model, tokenizer, probe_task)
        if not bool(torch.isfinite(logits).all()):
            raise ArithmeticError("Nonfinite reload logits")
        return bytes(logits.contiguous().numpy().tobytes())

    before_reload = checked_logits()
    _publish(folder / "logits-before.f32", before_reload)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.zero_()
    new_opt = update.optimizer(model)
    restored = state.load(path, model, new_opt, bindings)
    after_reload = checked_logits()
    _publish(folder / "logits-after.f32", after_reload)
    if (
        restored != position
        or before_reload != after_reload
        or state.adapter_hash(model) != after
        or state.optimizer_hash(new_opt) != manifest["optimizer_sha256"]
    ):
        raise ArithmeticError("Checkpoint failed exact adapter, AdamW, or logit reload")
    _check_optimizer_steps(new_opt, position.next_update)
    for p in path.iterdir():
        with p.open("rb") as stream:
            os.fsync(stream.fileno())
    _sync_directory(path)
    _sync_directory(folder)
    return new_opt, {
        "checkpoint": {
            "attempt": attempt,
            "updates": position.next_update,
            "adapter_sha256": after,
            "optimizer_sha256": manifest["optimizer_sha256"],
            "manifest_sha256": file_sha(path / "manifest.json"),
        },
        "post_update_kl": kl,
        "base": base_check,
        "logits_equal": True,
        "probe_case_id": probe_task.case_id,
        "objective": asdict(metrics),
        **({"kl_reference": reference_evidence} if anchor is not None else {}),
    }


def _prepare_attempt(
    folder: Path,
    scheduled: dict[str, Any],
    policy: str,
    update_index: int,
    public: dict[str, PublicTask],
    keys: dict[str, Any],
    torch: Any,
    model: Any,
    tokenizer: Any,
) -> tuple[FermionicRunBatch, AnswerKeyUpdate, int, int]:
    slots, groups, evidence = [], [], []
    parsed = mixed = 0
    for j, (case, seed) in enumerate(zip(scheduled["cases"], scheduled["seeds"], strict=True)):
        path = folder / f"group-{j}.json"
        items, texts = _rollout(path, public[case], seed, DRAWS, torch, model, tokenizer)
        key = _rational(keys[case]["key"])
        answers = [
            None if s.truncated else final_answer(text)
            for s, text in zip(items, texts, strict=True)
        ]
        parsed += sum(value is not None for value in answers)
        mixed += int(
            key in answers and any(value is not None and value != key for value in answers)
        )
        source = {"case_id": case, "teacher": keys[case], "rollout_sha256": file_sha(path)}
        slots.extend(items)
        evidence.append(source)
        groups.append(reward_group(items, texts, key, digest(source)))
    path = folder / "batch.json"
    batch = FermionicRunBatch(update_index, BRANCH, policy, tuple(slots), path, "")
    batch_payload = _batch_bytes(batch)
    _match_or_write(path, decode_json(batch_payload))
    batch = FermionicRunBatch(
        update_index, BRANCH, policy, tuple(slots), path, sha256(batch_payload)
    )
    feedback = AnswerKeyUpdate(batch.persisted_sha256, tuple(groups))
    batch.check()
    feedback.check(batch)
    _match_or_write(
        folder / "rewards.json",
        {
            "batch_sha256": batch.persisted_sha256,
            "evidence": evidence,
            "groups": [asdict(group) for group in groups],
        },
    )
    return batch, feedback, parsed, mixed


def _final(
    output: Path,
    plan: dict[str, Any],
    progress: Progress,
    reason: str,
) -> dict[str, Any]:
    pending_attempt = _attempt_dir(output, progress.attempts)
    pending = pending_attempt / "step-claim.json"
    unresolved = file_sha(pending) if pending.exists() else None
    checkpoint = progress.last_checkpoint
    return {
        "protocol_sha256": plan["protocol_sha256"],
        "plan_sha256": file_sha(output / "plan.json"),
        "reason": reason,
        "attempts_completed": progress.attempts,
        "optimizer_updates": progress.updates,
        "optimizer_claims": progress.updates + int(_claimed(pending_attempt)),
        "uncommitted_claim_sha256": unresolved,
        "checkpoint": checkpoint,
        "checkpoint_result_sha256": (
            file_sha(_attempt_dir(output, checkpoint["attempt"]) / "result.json")
            if checkpoint is not None
            else None
        ),
    }


def train(
    root: Path,
    *,
    resume: bool = False,
    seal: bool = False,
    stop_after_updates: int | None = None,
) -> dict[str, Any] | None:
    campaign = Campaign.load(root)
    if campaign.version == WARM_VERSION and not campaign.protocol.get(
        "student_signal_passed", True
    ):
        raise ValueError("Frozen SFT student signal gate did not qualify GRPO")
    public, keys = _training_data(campaign)
    schedule, dropped = _schedule(campaign, keys)
    output = campaign.root / "student-training"
    plan = {
        "version": campaign.version,
        "protocol_sha256": campaign.protocol_sha256,
        "source_sha256": _plan_source(campaign, output / "plan.json"),
        "initial_adapter_sha256": campaign.initial_adapter,
        "max_updates": campaign.protocol["max_updates"],
        "schedule": schedule,
        "dropped": dropped,
        **campaign.reference_binding(),
    }
    if stop_after_updates is not None and not 1 <= stop_after_updates <= plan["max_updates"]:
        raise ValueError("Invalid per-invocation update bound")
    if seal and (not resume or stop_after_updates is not None):
        raise ValueError("Use --resume --seal to close a stopped run")
    with _locked(output), _locked(campaign.root / ".student-gpu1"):
        _generation_open(campaign)
        if (output / "plan.json").exists() != resume:
            raise ValueError("Use --resume for established training output")
        _warm_export(campaign, tensors=False)
        _match_or_write(output / "plan.json", plan)
        progress = _history(output, plan)
        final_path = output / "final.json"
        if final_path.exists():
            current = _read(final_path)
            expected = _final(output, plan, progress, current["reason"])
            if current != expected:
                raise ValueError("Final selection differs from the committed training chain")
            return expected
        if seal or progress.attempts == len(schedule) or progress.updates == plan["max_updates"]:
            reason = (
                "sealed"
                if seal
                else "update_cap"
                if progress.updates == plan["max_updates"]
                else "schedule_exhausted"
            )
            result = _final(output, plan, progress, reason)
            if (latest := progress.last_checkpoint) is not None:
                _checkpoint(
                    _attempt_dir(output, latest["attempt"]) / "checkpoint",
                    latest["manifest_sha256"],
                    verify_files=True,
                )
            _write(final_path, result)
            return result
        if _claimed(_attempt_dir(output, progress.attempts)):
            raise ValueError(
                "Uncommitted optimizer claim. Use --resume --seal to select the last verified step"
            )

        from tools.student_rl14b import state, update
        from tools.student_rl14b.smoke import base_evidence

        tensors = _warm_export(campaign, tensors=True)
        launch = Path(tempfile.mkdtemp(prefix="launch-", dir=output))
        torch, model, tokenizer = _load_model(launch)
        anchor = None
        if tensors is not None:
            params = _install_warm_weights(torch, model, tensors, campaign.initial_adapter)
            del tensors
            anchor = WarmReference(torch, model, params, campaign.initial_adapter)
            import numpy as np

            seed = _seed(
                "fresh-grpo-rng",
                campaign.protocol["training_generation_seed"],
                version=campaign.version,
            )
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
        base = base_evidence(model)
        _match_or_write(output / "base.json", base)
        opt = update.optimizer(model)
        _check_optimizer_steps(opt, 0)
        position = Position(BRANCH)
        if (latest := progress.last_checkpoint) is not None:
            index = latest["attempt"]
            checkpoint_path = _attempt_dir(output, index) / "checkpoint"
            _checkpoint(checkpoint_path, latest["manifest_sha256"], verify_files=True)
            position = state.load(checkpoint_path, model, opt, _bindings(output, index))
        if (
            position != Position(BRANCH, progress.updates)
            or state.adapter_hash(model) != progress.adapter_sha256
        ):
            raise ValueError("Native resume position or initial adapter changed")
        _check_optimizer_steps(opt, progress.updates)
        initial_updates = progress.updates
        for i in range(progress.attempts, len(schedule)):
            folder = _attempt_dir(output, i)
            _directory(folder)
            if _claimed(folder) or (folder / "result.json").exists():
                raise ValueError("Attempt was already claimed or completed")
            before = progress.adapter_sha256
            batch, feedback, parsed, mixed = _prepare_attempt(
                folder,
                schedule[i],
                before,
                position.next_update,
                public,
                keys,
                torch,
                model,
                tokenizer,
            )
            if state.adapter_hash(model) != before:
                raise ValueError("Rollout generation changed the adapter")
            row = {
                "attempt": i,
                "schedule": schedule[i],
                "before": before,
                "status": "skipped",
                "updates_before": position.next_update,
                "parseable": parsed,
                "mixed": mixed,
            }
            names = {f"group-{j}.json" for j in range(GROUPS)} | {"batch.json", "rewards.json"}
            if parsed >= MIN_PARSED and mixed >= MIN_MIXED:
                opt, result = _perform_step(
                    output,
                    i,
                    batch,
                    feedback,
                    position,
                    opt,
                    torch,
                    model,
                    tokenizer,
                    public[schedule[i]["cases"][0]],
                    base,
                    anchor,
                )
                row.update(result, status="committed")
                names |= {
                    "step-claim.json",
                    "actions.json",
                    "logits-before.f32",
                    "logits-after.f32",
                }
                progress.last_checkpoint = result["checkpoint"]
                progress.adapter_sha256 = result["checkpoint"]["adapter_sha256"]
                progress.updates = position.next_update
            row["evidence"] = {name: file_sha(folder / name) for name in names}
            _write(folder / "result.json", row)
            progress.attempts += 1
            print(
                f"Attempt {i + 1}: {row['status']}, {progress.updates} optimizer updates",
                flush=True,
            )
            if progress.updates == plan["max_updates"]:
                break
            if (
                stop_after_updates is not None
                and progress.updates - initial_updates == stop_after_updates
            ):
                if progress.attempts < len(schedule):
                    return None
        reason = "update_cap" if progress.updates == plan["max_updates"] else "schedule_exhausted"
        result = _final(output, plan, progress, reason)
        _write(final_path, result)
        return result


def _selected_checkpoint(campaign: Campaign, *, verify_files: bool) -> tuple[Path, dict[str, Any]]:
    output = campaign.root / "student-training"
    final_path = output / "final.json"
    final = _read(final_path)
    checkpoint = final["checkpoint"]
    plan_path = output / "plan.json"
    if (
        final["protocol_sha256"] != campaign.protocol_sha256
        or final["plan_sha256"] != file_sha(plan_path)
        or not isinstance(checkpoint, dict)
        or not 1
        <= final["optimizer_updates"]
        == checkpoint["updates"]
        <= campaign.protocol["max_updates"]
        or not 0 <= checkpoint["attempt"] < final["attempts_completed"]
        or final["reason"] not in ("sealed", "update_cap", "schedule_exhausted")
    ):
        raise ValueError("Adapter capture requires the final committed training checkpoint")
    plan = _read(plan_path)
    if (
        plan["version"] != campaign.version
        or plan["protocol_sha256"] != campaign.protocol_sha256
        or plan["source_sha256"] != _plan_source(campaign, plan_path)
        or plan["initial_adapter_sha256"] != campaign.initial_adapter
        or any(plan.get(key) != value for key, value in campaign.reference_binding().items())
        or plan["max_updates"] != campaign.protocol["max_updates"]
        or final["attempts_completed"] > len(plan["schedule"])
    ):
        raise ValueError("Training plan changed")
    if campaign.version == WARM_VERSION:
        history = _history(output, plan)
        if final != _final(output, plan, history, final["reason"]):
            raise ValueError("Warm-start final selection differs from the committed training chain")
    folder = _attempt_dir(output, checkpoint["attempt"])
    raw = (folder / "result.json").read_bytes()
    result = decode_json(raw)
    if (
        not isinstance(result, dict)
        or sha256(raw) != final["checkpoint_result_sha256"]
        or result["status"] != "committed"
        or result["checkpoint"] != checkpoint
        or result["logits_equal"] is not True
        or result["evidence"]["logits-before.f32"] != result["evidence"]["logits-after.f32"]
    ):
        raise ValueError("Final adapter has no exact reload receipt")
    for i in range(checkpoint["attempt"] + 1, final["attempts_completed"]):
        if _read(_attempt_dir(output, i) / "result.json")["status"] != "skipped":
            raise ValueError("Final selection omits a later committed checkpoint")
    path = folder / "checkpoint"
    body = _checkpoint(path, checkpoint["manifest_sha256"], verify_files=verify_files)
    if (
        body["position"] != {"branch": BRANCH, "next_update": checkpoint["updates"]}
        or body["bindings"] != _bindings(output, checkpoint["attempt"])
        or body["adapter_sha256"] != checkpoint["adapter_sha256"]
        or body["optimizer_sha256"] != checkpoint["optimizer_sha256"]
        or (campaign.version == VERSION and body["adapter_sha256"] == runtime.INITIAL)
    ):
        raise ValueError("Selection and native checkpoint identity disagree")
    return path, {**checkpoint, "final_sha256": file_sha(final_path)}


def _capture_plan(
    campaign: Campaign,
    arm: str,
    *,
    verify_files: bool,
) -> tuple[dict[str, Any], Path | None]:
    adapter_path = None
    selection = None
    if arm == "adapter":
        adapter_path, selection = _selected_checkpoint(campaign, verify_files=verify_files)
    elif arm == "original":
        if not campaign.protocol.get("include_original_arm", False):
            raise ValueError("Original arm requires include_original_arm in the warm protocol")
    elif arm != "baseline":
        raise ValueError("Unknown paired holdout arm")
    output = campaign.root / "evaluation" / arm
    policy = campaign.initial_adapter if arm == "baseline" else runtime.INITIAL
    if selection is not None:
        policy = selection["adapter_sha256"]
    return {
        "version": campaign.version,
        "arm": arm,
        "protocol_sha256": campaign.protocol_sha256,
        "holdout_public_sha256": campaign.protocol["holdout_public_sha256"],
        "source_sha256": _plan_source(campaign, output / "plan.json"),
        "initial_adapter_sha256": campaign.initial_adapter,
        "policy_sha256": policy,
        "selection": selection,
        **campaign.reference_binding(),
    }, adapter_path


def _case_path(output: Path, index: int) -> Path:
    return output / f"case-{index + 1:02d}.json"


def _read_arm(
    campaign: Campaign,
    arm: str,
    tasks: list[PublicTask],
    plan: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    output = campaign.root / "evaluation" / arm
    manifest = _read(output / "manifest.json")
    if (
        not isinstance(manifest, dict)
        or manifest["plan"] != plan
        or _read(output / "plan.json") != plan
    ):
        raise ValueError(f"{arm} capture has foreign identity")
    paths = [_case_path(output, i) for i in range(len(tasks))]
    if set(manifest["receipts"]) != {p.name for p in paths}:
        raise ValueError(f"{arm} capture receipts are incomplete")
    rows = []
    for i, (path, task) in enumerate(zip(paths, tasks, strict=True)):
        raw = path.read_bytes()
        if sha256(raw) != manifest["receipts"][path.name]:
            raise ValueError(f"{arm} holdout receipt changed")
        row = decode_json(raw)
        if not isinstance(row, dict):
            raise ValueError("Invalid holdout receipt")
        _checked_rollout(row, task, _holdout_seed(campaign, i), campaign.protocol["holdout_draws"])
        rows.append(row)
    return manifest, rows


def capture(root: Path, arm: str, *, resume: bool = False) -> dict[str, Any]:
    campaign = Campaign.load(root)
    if arm == "adapter":
        _generation_open(campaign)
    tasks = _holdout(campaign)
    plan, adapter_path = _capture_plan(campaign, arm, verify_files=False)
    parent = campaign.root / "evaluation"
    _directory(parent)
    output = parent / arm
    with _locked(output), _locked(campaign.root / ".student-gpu1"):
        if (output / "plan.json").exists() != resume:
            raise ValueError(f"Use --resume for established {arm} output")
        if (output / "manifest.json").exists():
            _warm_export(campaign, tensors=False)
            return _read_arm(campaign, arm, tasks, plan)[0]
        _generation_open(campaign)
        _match_or_write(output / "plan.json", plan)

        from tools.student_rl14b.state import adapter_hash
        from tools.student_rl14b_eval.adapter import copy_frozen_adapter

        if adapter_path is not None:
            current, _ = _capture_plan(campaign, arm, verify_files=True)
            if current != plan:
                raise ValueError("Final adapter changed before capture")
        tensors = _warm_export(campaign, tensors=arm == "baseline")
        launch = Path(tempfile.mkdtemp(prefix="launch-", dir=output))
        torch, model, tokenizer = _load_model(launch)
        if adapter_path is not None:
            copy_frozen_adapter(model, adapter_path / "adapter.safetensors", plan["policy_sha256"])
        elif tensors is not None:
            _install_warm_weights(torch, model, tensors, plan["policy_sha256"])
            del tensors
        model.requires_grad_(False)
        if adapter_hash(model) != plan["policy_sha256"]:
            raise ValueError("Holdout model did not load the intended policy")
        receipts = {}
        for i, task in enumerate(tasks):
            path = _case_path(output, i)
            _rollout(
                path,
                task,
                _holdout_seed(campaign, i),
                campaign.protocol["holdout_draws"],
                torch,
                model,
                tokenizer,
            )
            receipts[path.name] = file_sha(path)
            print(f"{arm}: captured holdout case {i + 1}/{len(tasks)}", flush=True)
        if adapter_hash(model) != plan["policy_sha256"]:
            raise ValueError("Holdout inference changed the adapter")
        manifest = {"plan": plan, "receipts": receipts}
        _write(output / "manifest.json", manifest)
        return manifest


def _metrics(correct: int, parsed: int, draws: int) -> dict[str, Any]:
    return {
        "correct": correct,
        "parseable": parsed,
        "draws": draws,
        "accuracy": correct / draws,
        "parseability": parsed / draws,
        "accuracy_among_parsed": correct / parsed if parsed else None,
    }


def _quantile(values: list[float], p: float) -> float:
    offset = (len(values) - 1) * p
    lower = int(offset)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (offset - lower) * (values[upper] - values[lower])


def paired_statistics(
    per_case: list[tuple[int, int, int, int]],
    seed: int,
    draws_per_case: int = HOLDOUT_DRAWS,
    *,
    version: str = VERSION,
) -> dict[str, Any]:
    """Rows hold baseline correct/parsed and adapter correct/parsed."""
    cases = len(per_case)
    if (
        not cases
        or not 1 <= draws_per_case <= HOLDOUT_DRAWS
        or any(
            not (0 <= bc <= bp <= draws_per_case and 0 <= ac <= ap <= draws_per_case)
            for bc, bp, ac, ap in per_case
        )
    ):
        raise ValueError("Invalid original paired case counts")
    draws = cases * draws_per_case
    bc, bp, ac, ap = map(sum, zip(*per_case, strict=True))
    baseline = _metrics(bc, bp, draws)
    adapter = _metrics(ac, ap, draws)
    changes = [after - before for before, _, after, _ in per_case]
    observed = sum(changes)
    nonzero = [d for d in changes if d]
    bootstrap_seed = _seed("bootstrap", seed, version=version)
    boot = random.Random(bootstrap_seed)
    estimates = sorted(
        sum(changes[boot.randrange(cases)] for _ in range(cases)) / draws
        for _ in range(BOOTSTRAP_REPS)
    )
    sign_seed = seed
    rng = random.Random(sign_seed)
    extreme = 0
    for _ in range(SIGN_FLIP_REPS):
        bits = rng.getrandbits(len(nonzero))
        statistic = sum(d if bits & (1 << j) else -d for j, d in enumerate(nonzero))
        extreme += statistic >= observed
    return {
        "baseline": baseline,
        "adapter": adapter,
        "delta_adapter_minus_baseline": {
            "accuracy": observed / draws,
            "parseability": (ap - bp) / draws,
            "accuracy_among_parsed": ac / ap - bc / bp if ap and bp else None,
        },
        "improved_tied_worse": {
            "improved": sum(d > 0 for d in changes),
            "tied": sum(d == 0 for d in changes),
            "worse": sum(d < 0 for d in changes),
        },
        "accuracy_delta_cluster_bootstrap": {
            "unit": "case",
            "replicates": BOOTSTRAP_REPS,
            "seed": bootstrap_seed,
            "confidence": 0.95,
            "percentile_interval": [_quantile(estimates, 0.025), _quantile(estimates, 0.975)],
        },
        "accuracy_delta_sign_flip": {
            "unit": "case",
            "replicates": SIGN_FLIP_REPS,
            "seed": sign_seed,
            "alternative": "adapter accuracy greater",
            "extreme": extreme,
            "p_value": (extreme + 1) / (SIGN_FLIP_REPS + 1),
        },
    }


def _paired_captures(
    campaign: Campaign, tasks: list[PublicTask], arms: tuple[str, ...]
) -> tuple[dict[str, Any], dict[str, Any]]:
    saves = {}
    manifests = {}
    for arm in arms:
        plan, _ = _capture_plan(campaign, arm, verify_files=False)
        manifests[arm], saves[arm] = _read_arm(campaign, arm, tasks, plan)
    for matched in zip(*(saves[arm] for arm in arms), strict=True):
        if any(row["prompt_ids"] != matched[0]["prompt_ids"] for row in matched[1:]):
            raise ValueError("Holdout arms used different prompt tokens")
    return manifests, saves


def _score(campaign: Campaign, comparison: str, finalize_without_grpo: bool) -> dict[str, Any]:
    include_original = campaign.protocol.get("include_original_arm", False)
    original_comparison = comparison == "original-vs-sft"
    if comparison not in ("grpo", "original-vs-sft") or (
        original_comparison and not include_original
    ):
        raise ValueError("Original comparison requires include_original_arm in the warm protocol")
    if finalize_without_grpo and not original_comparison:
        raise ValueError("Finalizing without GRPO requires original-vs-sft scoring")
    tasks = _holdout(campaign)
    _warm_export(campaign, tensors=False)
    output = campaign.root / "evaluation"
    closed = output / "closed-without-grpo.json"
    arms = ("original", "baseline") if original_comparison else ("baseline", "adapter")
    if not original_comparison:
        _generation_open(campaign)
    adapter_complete = (output / "adapter/manifest.json").exists()
    required_arms = (*arms, "original") if include_original and not original_comparison else arms
    if original_comparison and adapter_complete:
        required_arms = (*arms, "adapter")
    manifests, saves = _paired_captures(campaign, tasks, required_arms)
    capture_hashes = {arm: file_sha(output / arm / "manifest.json") for arm in arms}
    if original_comparison and not adapter_complete:
        if not finalize_without_grpo and not closed.exists():
            raise ValueError(
                "Finish GRPO capture or use --finalize-without-grpo before opening references"
            )
        _match_or_write(
            closed,
            {
                "protocol_sha256": campaign.protocol_sha256,
                "capture_manifests": capture_hashes,
            },
        )
    elif finalize_without_grpo or (original_comparison and closed.exists()):
        raise ValueError("Cannot close without GRPO after a completed adapter capture")
    # Opening the reference is a separate stage and follows both complete captures.
    references = campaign.frozen("holdout_reference_sha256")
    if not isinstance(references, dict) or set(references) != {task.case_id for task in tasks}:
        raise ValueError("Require exactly one frozen reference per holdout case")
    truth = {case: _rational(answer) for case, answer in references.items()}
    cases = []
    stats_rows = []
    for i, task in enumerate(tasks):
        target = truth[task.case_id]
        counts: list[int] = []
        results = {}
        for arm in arms:
            draws = saves[arm][i]["draws"]
            answers = [None if draw["truncated"] else final_answer(draw["text"]) for draw in draws]
            correct = sum(ans == target for ans in answers)
            parsed = sum(ans is not None for ans in answers)
            counts.extend((correct, parsed))
            results[arm] = [
                {
                    "seed": draw["seed"],
                    "parsed": answer is not None,
                    "correct": answer == target,
                    "truncated": draw["truncated"],
                }
                for draw, answer in zip(draws, answers, strict=True)
            ]
        bc, bp, ac, ap = counts
        stats_rows.append((bc, bp, ac, ap))
        cases.append({"case_id": task.case_id, **results})
    draw_count = campaign.protocol["holdout_draws"]
    report = {
        "version": campaign.version,
        "protocol_sha256": campaign.protocol_sha256,
        "reference_sha256": campaign.protocol["holdout_reference_sha256"],
        "adapter_checkpoint": manifests[arms[1]]["plan"]["selection"],
        "capture_manifests": capture_hashes,
        "holdout_cases": len(tasks),
        "draws_per_case_per_arm": draw_count,
        "primary": "paired exact accuracy over all scheduled draws",
        "statistics": paired_statistics(
            stats_rows, campaign.protocol["statistics_seed"], draw_count, version=campaign.version
        ),
        "cases": cases,
    }
    if campaign.version == WARM_VERSION:
        report.update(
            comparison=comparison,
            comparison_arms={"baseline": arms[0], "adapter": arms[1]},
            policy_sha256={arm: manifests[arm]["plan"]["policy_sha256"] for arm in arms},
            **campaign.reference_binding(),
        )
    _match_or_write(
        output / ("original-vs-sft.json" if original_comparison else "report.json"), report
    )
    return report


def score(
    root: Path, *, comparison: str = "grpo", finalize_without_grpo: bool = False
) -> dict[str, Any]:
    campaign = Campaign.load(root)
    if campaign.version == WARM_VERSION:
        with _locked(campaign.root / ".student-gpu1"):
            return _score(campaign, comparison, finalize_without_grpo)
    return _score(campaign, comparison, finalize_without_grpo)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    train_parser = subcommands.add_parser("train")
    train_parser.add_argument("root", type=Path)
    train_parser.add_argument("--resume", action="store_true")
    train_parser.add_argument(
        "--seal", action="store_true", help="seal the last committed checkpoint"
    )
    train_parser.add_argument("--stop-after-updates", type=int)
    capture_parser = subcommands.add_parser("capture")
    capture_parser.add_argument("arm", choices=("baseline", "adapter", "original"))
    capture_parser.add_argument("root", type=Path)
    capture_parser.add_argument("--resume", action="store_true")
    score_parser = subcommands.add_parser("score")
    score_parser.add_argument("root", type=Path)
    score_parser.add_argument("--comparison", choices=("grpo", "original-vs-sft"), default="grpo")
    score_parser.add_argument("--finalize-without-grpo", action="store_true")
    inspect_parser = subcommands.add_parser(
        "inspect-warm-start", help="compute native PEFT adapter hashes on CPU"
    )
    inspect_parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        finished = train(
            args.root,
            resume=args.resume,
            seal=args.seal,
            stop_after_updates=args.stop_after_updates,
        )
        if finished is not None:
            print(finished, flush=True)
    elif args.command == "capture":
        capture(args.root, args.arm, resume=args.resume)
    elif args.command == "inspect-warm-start":
        hashes, _ = _warm_tensor_hashes(args.directory)
        print(json.dumps(hashes, sort_keys=True, indent=2), flush=True)
    else:
        result = score(
            args.root, comparison=args.comparison, finalize_without_grpo=args.finalize_without_grpo
        )
        print(result["statistics"], flush=True)


if __name__ == "__main__":
    main()
