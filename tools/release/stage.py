"""Export the two selected checkpoints and freeze explicit public payload manifests."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from inference import BASE, REVISION, canonical, tensor_hash
from peft import LoraConfig
from safetensors.torch import load_file, save_file

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
OUT = ROOT / "artifacts/releases/t13"
SOURCE = ROOT / "artifacts/releases/qwen3-14b-rlvr-normal-order-r32"
ARCHIVE = ROOT / "artifacts/ppo-overnight-20261216/run-02-continuation"
BATCH = ARCHIVE / "matched/grpo/batch-12"
RLAIF_HASH = "83c2cfff9c137dfc4407cde2e1ea77823aebbbb8c6379569ea648c2c7df93175"
RLVR_HASH = "11de4b54d6c65a1821b6c8018f21c8e47f933698db12b3362da54dbddb89d32b"
RLVR_WEIGHTS_HASH = "3634a78e0a5cf02594d805d525d78d376d342a0cbf6fca26fa6cc9fa90b865f9"
RLVR_MANIFEST_HASH = "ba59341b84af66c8c883e851779c2c10250d3a24cef3a5a8ff6e357b626d3a86"
RLVR_RESULT_HASH = "6b9bda8790182ae594900cb7491afe9c9ca004e20519b52b166150db0b04dfe4"
REPORT_HASH = "288b2e72e7349afec623e3014daaa298be4e81b14ab70a16af6fdb558ad41288"
CHECKPOINT_HASH = "bb5543be0f9ffc9bcddb67d59b3e47ed322b034072cef390aa32bc372d63b120"
CACHE_HASH = "5c48bcdaba1f6fef2a761bbc52ddc096a2e54d3ea8ed45b5e4a38c07ed1480f9"
TEMPLATE_HASH = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
BASE_AUDIT = ROOT / "results/reviews/model_cache_audit_qwen3_14b_v1.json"
ONLINE_PLAN_HASH = "5fe5a92675f719ee11acd204b1252717dfb71a69ba936dab649a115e485a1b27"
BINDING_HASH = "ed9e9947be8f01ba53d71cd576cb4e6a9b3ba098aa92d879432a510f06872e49"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Input file does not match the selected checkpoint: {path}")
    return path


def write(path, value):
    path.write_bytes(canonical(value) + b"\n")


def file_record(path):
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def sources():
    base = json.loads(pinned(BASE_AUDIT, CACHE_HASH).read_bytes())
    if (base["model_id"], base["revision"]) != (BASE, REVISION):
        raise ValueError("Base model audit differs")
    files = {row["name"]: {"bytes": row["bytes"], "sha256": row["sha256"]} for row in base["files"]}
    return {"repo_id": BASE, "revision": REVISION, "files": files}


def export_rlvr(folder):
    pins = {
        "adapter_config.json": "18b12e68420a8af03b08313e00584c864e30b7a58ea6982f551cf3819c644a22",
        "adapter_model.safetensors": RLVR_WEIGHTS_HASH,
    }
    for name, expected in pins.items():
        shutil.copyfile(pinned(SOURCE / name, expected), folder / name)


def export_rlaif(folder):
    binding_path = pinned(ARCHIVE / "eval/binding.json", BINDING_HASH)
    pinned(ARCHIVE / "online-plan.json", ONLINE_PLAN_HASH)
    binding = json.loads(binding_path.read_bytes())
    report = json.loads(pinned(BATCH / "report.json", REPORT_HASH).read_bytes())
    checkpoint = BATCH / "checkpoint"
    manifest = json.loads(pinned(checkpoint / "manifest.json", CHECKPOINT_HASH).read_bytes())
    identity = {"branch": "grpo", "next_update": 12}
    record = binding["policies"]["grpo"]
    if (
        binding["plan_sha256"] != ONLINE_PLAN_HASH
        or binding["common_training_batches"] != 12
        or record["report_sha256"] != REPORT_HASH
        or record["manifest_sha256"] != CHECKPOINT_HASH
        or report["failures"]
        or report["updates"] != 12
        or report["checkpoint"]["position"] != identity
        or manifest["position"] != identity
        or manifest["adapter_sha256"] != RLAIF_HASH
        or record["adapter_sha256"] != RLAIF_HASH
    ):
        raise ValueError("Not the evaluated GRPO seed 1 batch 12")
    source = pinned(
        checkpoint / "adapter.safetensors", manifest["files_sha256"]["adapter.safetensors"]
    )
    archive = load_file(source)
    if tensor_hash(archive) != RLAIF_HASH:
        raise ValueError("RLAIF archive tensor identity differs")
    exported = {key.replace(".default.weight", ".weight"): archive[key] for key in sorted(archive)}
    save_file(exported, folder / "adapter_model.safetensors", metadata={"format": "pt"})
    config = LoraConfig(
        base_model_name_or_path=BASE,
        revision=REVISION,
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        inference_mode=True,
    )
    config.save_pretrained(folder)


def verify_export(folder, identity, rank):
    config = json.loads((folder / "adapter_config.json").read_bytes())
    if (
        config["base_model_name_or_path"],
        config["revision"],
        config["r"],
        config["lora_alpha"],
        config["lora_dropout"],
        config["bias"],
        config["task_type"],
        config["inference_mode"],
        set(config["target_modules"]),
    ) != (
        BASE,
        REVISION,
        rank,
        2 * rank,
        0.0,
        "none",
        "CAUSAL_LM",
        True,
        {"q_proj", "k_proj", "v_proj", "o_proj"},
    ):
        raise ValueError("Unexpected PEFT settings")
    tensors = load_file(folder / "adapter_model.safetensors")
    names = {
        f"base_model.model.model.layers.{layer}.self_attn.{target}.lora_{side}.weight"
        for layer in range(40)
        for target in ("q_proj", "k_proj", "v_proj", "o_proj")
        for side in ("A", "B")
    }
    if set(tensors) != names:
        raise ValueError("PEFT keys do not match the 40-layer q/k/v/o adapter topology")
    archive = {re.sub(r"\.weight$", ".default.weight", key): v for key, v in tensors.items()}
    if tensor_hash(archive) != identity:
        raise ValueError("Exported tensor identity differs from the evaluated checkpoint")


PROMPTS = {
    "RLVR": (
        "For one bosonic mode with [a, a†] = 1, normal order a a†. "
        "Put all creation operators to the left and give the resulting polynomial."
    ),
    "RLAIF": (
        "Find the energy coefficients through second order for target index 0 in H = H0 + λV. "
        "H0 = diag(0, 2) and V = [[0, 1], [1, 0]]. "
        "Use exact rational coefficients (E0, E1, E2). End with exactly one "
        '<final>{"kind":"series","coefficients":["E0","E1","E2"]}</final> block, '
        "replacing each placeholder with an integer or reduced signed fraction."
    ),
}


def stage(kind, base):
    name = f"Qwen3-14B-CMT-{kind}"
    repo = f"RenormalizationTech/{name}"
    folder = OUT / name
    manifest_path = OUT / f"{kind.lower()}.manifest.json"
    identity, rank, export = (
        (RLVR_HASH, 32, export_rlvr) if kind == "RLVR" else (RLAIF_HASH, 8, export_rlaif)
    )
    if folder.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to replace the reviewed release at {folder}")
    with tempfile.TemporaryDirectory(dir=OUT, prefix="export-") as temporary:
        pending = Path(temporary) / name
        pending.mkdir()
        export(pending)
        verify_export(pending, identity, rank)
        license_path = pinned(SOURCE / "LICENSE", base["files"]["LICENSE"]["sha256"])
        for path, dest in (
            (license_path, "LICENSE"),
            (TOOLS / "requirements.txt", "requirements.txt"),
            (TOOLS / "inference.py", "inference.py"),
            (TOOLS / f"{kind.lower()}.md", "README.md"),
        ):
            shutil.copyfile(path, pending / dest)
        write(
            pending / "fixture.json",
            {
                "repo_id": repo,
                "semantic_tensor_sha256": identity,
                "tensor_count": 320,
                "chat_template_sha256": TEMPLATE_HASH,
                "inference": {
                    "prompt": PROMPTS[kind],
                    "seed": 26121813,
                    "tail_seed": 26121814,
                    "direct_tokens": 128,
                },
            },
        )
        write(
            pending / "provenance.json",
            {
                "base": {"repo_id": BASE, "revision": REVISION, "files": base["files"]},
                "repo_id": repo,
                "license": "Apache-2.0",
                "semantic_tensor_sha256": identity,
                "semantic_hash_naming": "insert .default before .weight in sorted PEFT keys",
                "rank": rank,
                "alpha": 2 * rank,
                "lineage": (
                    {
                        "checkpoint": "RLVR normal-order rank 32 update 120",
                        "checkpoint_manifest_sha256": RLVR_MANIFEST_HASH,
                        "accepted_result_sha256": RLVR_RESULT_HASH,
                    }
                    if kind == "RLVR"
                    else {
                        "checkpoint": "Online matched teacher-key GRPO seed 1 batch 12",
                        "checkpoint_manifest_sha256": CHECKPOINT_HASH,
                        "training_plan_sha256": ONLINE_PLAN_HASH,
                        "checkpoint_report_sha256": REPORT_HASH,
                        "evaluation_binding_sha256": BINDING_HASH,
                    }
                ),
            },
        )
        files = {path.name: file_record(path) for path in sorted(pending.iterdir())}
        pending.rename(folder)
        write(
            manifest_path,
            {
                "schema_version": 1,
                "repo_id": repo,
                "private": False,
                "files": files,
                "semantic_tensor_sha256": identity,
            },
        )
    print(f"{folder}\n{manifest_path} SHA-256 {sha(manifest_path)}")


if __name__ == "__main__":
    OUT.mkdir(mode=0o700, exist_ok=True)
    base = sources()
    for kind in ("RLVR", "RLAIF"):
        stage(kind, base)
