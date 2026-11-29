"""Keep the accepted BF16 base/cache loader and attach only the needed rank variant."""

import math
import os
from pathlib import Path

from tools.student_rl14b import runtime as accepted
from tools.student_rl14b import state
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_reserved import runner as prior

from . import selection


def attach_rank32(torch, peft, base, trainable):
    rank = 32
    model = peft.get_peft_model(
        base,
        peft.LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(selection.TARGETS),
        ),
        autocast_adapter_dtype=True,
    )
    generator = torch.Generator(device="cpu").manual_seed(selection.INIT_SEED)
    with torch.no_grad():
        for name, param in sorted(model.named_parameters()):
            if ".lora_A." in name:
                radius = 1 / math.sqrt(param.shape[1])
                values = torch.empty(param.shape, dtype=torch.float32, device="cpu")
                values.uniform_(-radius, radius, generator=generator)
                param.copy_(values)
            elif ".lora_B." in name:
                param.zero_()
            param.requires_grad_(trainable and "lora_" in name)
    return model


def check_adapter(torch, model, rank, trainable):
    config = model.peft_config["default"]
    p.require(
        rank in selection.RANKS
        and config.r == rank
        and config.lora_alpha == 2 * rank
        and config.lora_dropout == 0.0
        and config.bias == "none"
        and set(config.target_modules) == set(selection.TARGETS)
        and not config.use_rslora
        and not config.use_dora
        and not config.rank_pattern
        and not config.alpha_pattern,
        "fixed FP32 attention-only LoRA geometry",
    )
    params = dict(model.named_parameters())
    adapter = {n: t for n, t in params.items() if "lora_" in n}
    p.require(
        len(adapter) == model.config.num_hidden_layers * len(selection.TARGETS) * 2
        and all(t.requires_grad == (trainable and n in adapter) for n, t in params.items()),
        "exact attention projection inventory and frozen base",
    )
    pairs = set()
    for name, tensor in adapter.items():
        layer, style, suffix = (
            name.rsplit(".", 3)[0],
            name.rsplit(".", 3)[1],
            name.rsplit(".", 3)[2:],
        )
        p.require(
            layer.rsplit(".", 1)[-1] in selection.TARGETS
            and style in ("lora_A", "lora_B")
            and suffix == ["default", "weight"]
            and tensor.dtype == torch.float32
            and tensor.ndim == 2
            and tensor.shape[0 if style == "lora_A" else 1] == rank
            and bool(torch.isfinite(tensor).all()),
            "exact LoRA tensor and rank",
        )
        if style == "lora_B":
            p.require(not bool(torch.count_nonzero(tensor)), "initial B=0 means no adapter effect")
        pairs.add((layer, style))
    p.require(
        all((layer, other) in pairs for layer, _ in pairs for other in ("lora_A", "lora_B")),
        "paired A/B per target",
    )
    return adapter.keys()


def load_rank32_base(out, gpu, snapshot, trainable):
    """Use identical cache and hardware checks while attaching rank 32 directly."""
    import peft
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    io = prior.prior
    uuid = io.GPU_UUIDS[gpu]
    seen = prior.occupancy(uuid)
    p.save(out / "launch-occupancy.json", seen)
    prior.require_headroom(uuid, os.environ.get("CUDA_VISIBLE_DEVICES", ""), seen["gpu"])
    p.require(torch.cuda.device_count() == 1, "one visible GPU")
    prior.require_logical_device(
        uuid,
        1,
        str(torch.cuda.get_device_properties(0).uuid),
        torch.cuda.is_bf16_supported(),
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    torch.cuda.reset_peak_memory_stats()
    parent = io.parent()
    inputs = parent["inputs_sha256"]
    audit = io.read(io.pin(p.path(io.MODEL_AUDIT), inputs[io.MODEL_AUDIT]))
    p.require(
        snapshot == Path(audit["snapshot"]) and snapshot.name == prior.native.REVISION,
        "pinned Qwen cache",
    )
    for item in audit["files"]:
        io.pin(snapshot / item["name"], item["sha256"])
    tokenizer = io.tokenizer(parent)
    tokenizer.padding_side = "left"
    p.require(not (set(range(42, 46)) & set(tokenizer.all_special_ids)), "synthetic token special")
    adapter_file = accepted.INITIAL_DIR / "adapter_model.safetensors"
    io.pin(adapter_file, inputs[str(adapter_file.relative_to(p.ROOT))])
    with safe_open(str(adapter_file), framework="pt", device="cpu") as source:
        initial_names = {key.removesuffix(".weight") + ".default.weight" for key in source.keys()}
    base = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=None,
    )
    base.to("cuda:0")
    model = attach_rank32(torch, peft, base, trainable)
    p.require(
        all(
            param.dtype == torch.bfloat16
            for name, param in model.named_parameters()
            if "lora_" not in name
        ),
        "base remains BF16",
    )
    head = model.get_output_embeddings()
    p.require(
        type(head) is torch.nn.Linear
        and head.weight.dtype == torch.bfloat16
        and not head.weight.requires_grad,
        "same frozen BF16 head",
    )
    return torch, model, tokenizer, initial_names


def load(out, gpu, snapshot, rank, trainable):
    p.require(rank in selection.RANKS, "supported frozen rank")
    if rank == 8:
        torch, model, tokenizer = prior.load_runtime(out, gpu, snapshot, trainable)
        initial_names = {n for n, _ in model.named_parameters() if "lora_" in n}
    else:
        torch, model, tokenizer, initial_names = load_rank32_base(out, gpu, snapshot, trainable)
    names = check_adapter(torch, model, rank, trainable)
    p.require(names == initial_names, "identical rank-8 and rank-32 target names")
    sha = state.adapter_hash(model)
    if rank == 8:
        p.require(sha == accepted.INITIAL, "exact zero-B a56")
    p.save(out / "rank-runtime.json", dict(rank=rank, adapter_sha256=sha, zero_b=True))
    return torch, model, tokenizer, sha
