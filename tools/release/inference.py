"""Standalone Qwen3 adapter examples and the fixed release replay fixture."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

BASE = "Qwen/Qwen3-14B"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
EOS = (151645, 151643)
CAP, RESERVE = 3072, 256
LIBRARIES = ("torch", "transformers", "peft", "accelerate", "safetensors", "huggingface_hub")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def tensor_hash(tensors):
    """Archive semantic hash, including each runtime parameter name, dtype and shape."""
    sha = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        tensor = value.detach().cpu().contiguous()
        sha.update(canonical([name, str(tensor.dtype), list(tensor.shape)]))
        sha.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


def runtime(bundle, base_snapshot=None):
    source = str(base_snapshot) if base_snapshot is not None else BASE
    options = {"local_files_only": True} if base_snapshot is not None else {
        "revision": REVISION, "token": False,
    }
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires CUDA and enough memory for the BF16 14B base")
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, **options)
    base = AutoModelForCausalLM.from_pretrained(
        source, trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda:0"}, use_safetensors=True, **options,
    )
    model = PeftModel.from_pretrained(
        base, bundle, local_files_only=True, autocast_adapter_dtype=True, is_trainable=False,
    ).eval()
    return model, tokenizer


def render(tokenizer, prompt, thinking):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        enable_thinking=thinking,
    )


def sample(model, context, budget, seed):
    x = torch.tensor([context], device=model.device, dtype=torch.long)
    config = GenerationConfig(
        max_new_tokens=budget, do_sample=True, temperature=0.6, top_k=20, top_p=0.95,
        bos_token_id=151643, pad_token_id=151643, eos_token_id=list(EOS), use_cache=True,
    )
    torch.manual_seed(seed)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=x, attention_mask=torch.ones_like(x), generation_config=config,
        )
    if generated.shape[0] != 1 or not torch.equal(generated[0, : x.shape[1]], x[0]):
        raise RuntimeError("Generation did not preserve the rendered input")
    ids = generated[0, x.shape[1] :].tolist()
    if (not 0 < len(ids) <= budget or any(token in EOS for token in ids[:-1])
            or len(ids) < budget and ids[-1] not in EOS):
        raise RuntimeError("Generation violated the token budget or EOS contract")
    return ids


def reserve_tail(tokenizer, context):
    opening, closing, injected = [
        tokenizer.encode(marker, add_special_tokens=False)
        for marker in ("<think>", "</think>", "</think>\n\n")
    ]
    if len(opening) != 1 or len(closing) != 1 or len(injected) != 2 or injected[:1] != closing:
        raise ValueError("Tokenizer thinking markers differ from the pinned Qwen3 contract")
    last = next((token for token in reversed(context) if token in (opening[0], closing[0])), None)
    return injected if last == opening[0] else []


def complete(model, tokenizer, prompt, mode, seed, tail_seed, direct_tokens=128):
    if mode not in ("direct", "reserved"):
        raise ValueError("Unknown decoder")
    if not 1 <= direct_tokens <= CAP:
        raise ValueError("Direct max token count must be in [1, 3072]")
    thinking = mode == "reserved"
    context = render(tokenizer, prompt, thinking)
    ids = sample(model, context, CAP - RESERVE if thinking else direct_tokens, seed)
    prefix_length = len(ids)
    forced = []
    if thinking and ids[-1] not in EOS:
        forced = reserve_tail(tokenizer, context + ids)
        tail = sample(model, context + ids + forced, RESERVE - len(forced), tail_seed)
        ids += forced + tail
    capped = ids[-1] not in EOS
    text = tokenizer.decode(
        ids if capped else ids[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False,
    )
    return {
        "prompt_tokens": len(context), "prompt_sha256": digest(context),
        "generated_tokens": len(ids), "tokens_sha256": digest(ids), "text": text,
        "capped": capped, "prefix_tokens": prefix_length, "forced_close_tokens": len(forced),
    }


def replay(bundle, base_snapshot, output, expected=None):
    spec = json.loads((bundle / "fixture.json").read_bytes())
    model, tokenizer = runtime(bundle, base_snapshot)
    loaded = {name: p for name, p in model.named_parameters() if ".lora_" in name}
    identity = tensor_hash(loaded)
    if identity != spec["semantic_tensor_sha256"] or len(loaded) != spec["tensor_count"]:
        raise ValueError("Loaded runtime adapter parameter identity differs")
    if any(p.device.type != "cuda" or p.requires_grad or p.dtype != torch.float32
           for p in loaded.values()):
        raise ValueError("Loaded adapters must be frozen CUDA FP32")
    template_hash = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    if template_hash != spec["chat_template_sha256"]:
        raise ValueError("Loaded tokenizer chat template differs")
    print(f"{bundle.name} loaded {len(loaded)} tensors, SHA-256 {identity}", flush=True)
    runs = {}
    for mode in ("direct", "reserved"):
        result = complete(model, tokenizer, mode=mode, **spec["inference"])
        runs[mode] = {key: value for key, value in result.items() if key != "text"}
        print(f"{mode}: {runs[mode]}", flush=True)
    receipt = {
        "repo_id": spec["repo_id"], "base_model": BASE, "base_revision": REVISION,
        "semantic_tensor_sha256": identity, "tensor_count": len(loaded),
        "chat_template_sha256": template_hash, "fixture_sha256": digest(spec), "runs": runs,
        "libraries": {name: importlib.metadata.version(name) for name in LIBRARIES},
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
    }
    if expected is not None and receipt != json.loads(expected.read_bytes()):
        raise ValueError("Exact replay differs from the reviewed receipt; use the tested GPU/runtime")
    with output.open("xb") as stream:
        stream.write(canonical(receipt) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--base-snapshot", type=Path)
    parser.add_argument("--mode", choices=("direct", "reserved"), required=True)
    parser.add_argument("--prompt", help="Defaults to the public example in fixture.json")
    args = parser.parse_args()
    spec = json.loads((args.bundle / "fixture.json").read_bytes())["inference"]
    if args.prompt is not None:
        spec["prompt"] = args.prompt
    model, tokenizer = runtime(args.bundle, args.base_snapshot)
    result = complete(model, tokenizer, mode=args.mode, **spec)
    print(result.pop("text"))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
