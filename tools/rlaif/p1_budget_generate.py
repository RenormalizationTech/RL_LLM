"""Generate paired reserved-thinking budgets on the frozen P1 training keys."""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.student_rl14b.contracts import digest, file_sha

REPO = Path(__file__).resolve().parents[2]
QUALIFICATION = REPO / "artifacts/rlaif-p1-qualification-v1"
ENSEMBLE = QUALIFICATION / "ensemble-v1"
DOSE = ENSEMBLE / "grpo-dose-v1"
PILOT = ENSEMBLE / "grpo-pilot-v1"
KEYS_SHA = "c374185b90fada50151efe432677c5290160222fdbff27c5f34b8106b72e0b0a"
SOURCES = {
    "qualify_g8.py": "2459e6c39a54b2c4709796ff44487b71a12d29626b8cca8dbe73d8626e3a7a09",
    "benchmark.py": "00a045247e5433bf6b6cdd50f2a6dbbf42110ef8c3d552d0fee4a514aacdc780",
}
VERSION = "p1-frozen-base-budget-v1"
CAPS = (4096, 3072, 2048, 1536, 1024)
RESERVE, DRAWS, PANEL_SIZE = 256, 4, 24
PANELS = ("screen", "confirm")
METRICS = ("parsed", "correct", "capped", "forced_close")


def load_plan(path):
    plan = evidence._read(path)
    keys = {row["case_id"]: row for row in evidence._read(PILOT / "keys.json", KEYS_SHA)}
    if type(plan.get("seed")) is not int or any(
        not isinstance(cases := plan.get(panel), list)
        or len(cases) != PANEL_SIZE
        or any(not isinstance(case, str) or case not in keys for case in cases)
        for panel in PANELS
    ):
        raise ValueError("Expected an integer seed and 24 pilot training case IDs in each panel")
    if len(set(plan["screen"] + plan["confirm"])) != PANEL_SIZE * 2:
        raise ValueError("Screen and confirmation must contain 48 distinct pilot training cases")
    return plan, keys


def load_module(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@cache
def decoder():
    for name, pin in SOURCES.items():
        if file_sha(DOSE / name) != pin:
            raise ValueError(f"Archived P1 source changed: {name}")
    old_path, old_bytecode = sys.path[:], sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(DOSE))
        qualify = load_module(DOSE / "qualify_g8.py", "_p1_budget_qualify")
        if Path(qualify.train.__file__).resolve() != DOSE / "train.py":
            raise ValueError("Unexpected archived qualification trainer")
        bench = load_module(DOSE / "benchmark.py", "_p1_budget_benchmark")
        _, _, pilot, scale = bench.sources()
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_bytecode
    settings = bench.sampler()
    if (bench.pairing.CAP, bench.pairing.RESERVE) != (max(CAPS), RESERVE):
        raise ValueError("Native P1 decoder budget changed")
    return SimpleNamespace(
        qualify=qualify, bench=bench, pilot=pilot, scale=scale, settings=settings
    )


def prefix_batch(native, torch, model, prompts, limit, seed):
    # The archived helper hardcodes the native 3840-token split.
    scale = native.scale
    if limit == native.bench.pairing.SPLIT:
        return scale.batch_prefix(torch, model, prompts, native.settings, seed)

    from transformers import GenerationConfig

    width = max(map(len, prompts))
    pad = native.settings["pad_token_id"]
    device = model.device
    ids = torch.tensor([[pad] * (width - len(row)) + list(row) for row in prompts], device=device)
    mask = torch.tensor(
        [[0] * (width - len(row)) + [1] * len(row) for row in prompts], device=device
    )
    config = GenerationConfig.from_dict(dict(native.settings, max_new_tokens=limit))
    torch.manual_seed(seed)
    with torch.inference_mode():
        generated = model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
    if generated.shape[0] != len(prompts) or not torch.equal(generated[:, :width], ids):
        raise ValueError("Batched generation changed its input prefix")
    return [scale.stop_at_eos(row) for row in generated[:, width:].tolist()]


def finish(native, tokenizer, markers, tail_draw, prompt, shared_prefix, cap, seed, key):
    pairing = native.bench.pairing
    split = cap - RESERVE
    prefix = shared_prefix[:split]
    pairing.checked(prefix, split)
    forced, tail = (), ()
    if prefix[-1] not in pairing.EOS:
        forced = markers.close if pairing.open_at_split(prompt, prefix, markers) else ()
        tail_limit = RESERVE - len(forced)
        tail = tail_draw(prompt + prefix + forced, tail_limit, seed)
        pairing.checked(tail, tail_limit)
    ids = prefix + forced + tail
    completion = native.bench.native.completion_ids(
        list(ids), dict(native.settings, max_new_tokens=cap)
    )
    return native.qualify.classify(
        native.pilot,
        key,
        {
            "text": tokenizer.decode(
                completion["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
            "truncated": completion["truncated"],
            "forced_close": bool(forced),
            "tokens": len(ids),
        },
    )


def blocks(cases, batch_size, shard, shards):
    cases_per_batch = batch_size // DRAWS
    for offset in range(0, len(cases), cases_per_batch):
        batch = offset // cases_per_batch
        if batch % shards == shard:
            yield offset * DRAWS, cases[offset : offset + cases_per_batch]


def sample_seed(seed, panel, stage, *parts):
    return int(digest([VERSION, seed, panel, stage, *parts])[:8], 16)


def capture(native, torch, model, tokenizer, args, seed, offset, records, pending):
    bench = native.bench
    prompts = [bench.render(tokenizer, record) for record in records]
    contexts = [prompt for prompt in prompts for _ in range(DRAWS)]
    limit = max(args.caps) - RESERVE
    prefixes = prefix_batch(
        native, torch, model, contexts, limit, sample_seed(seed, args.panel, "prefix", offset)
    )
    markers = bench.pairing.markers(tokenizer)
    tail_draw = bench.pairing.hf_draw(torch, model, lambda: None)
    for i, (record, prompt) in enumerate(zip(records, prompts, strict=True)):
        case = record["case_id"]
        if case not in pending:
            continue
        key = native.pilot.canonical(record["answer"])
        rows = []
        for draw, prefix in enumerate(prefixes[i * DRAWS : (i + 1) * DRAWS]):
            bench.pairing.checked(prefix, limit)
            tail_seed = sample_seed(seed, args.panel, "tail", case, draw)
            for cap in args.caps:
                row = finish(
                    native, tokenizer, markers, tail_draw, prompt, prefix, cap, tail_seed, key
                )
                rows.append({"cap": cap, "draw": draw, **row})
        yield {"case_id": case, "panel": args.panel, "rows": rows}


def validate_case(record, case, panel, caps):
    expected = [(cap, draw) for draw in range(DRAWS) for cap in caps]
    rows = record["rows"]
    valid = (
        record["case_id"] == case
        and record["panel"] == panel
        and [(row["cap"], row["draw"]) for row in rows] == expected
        and all(
            set(row) == {"cap", "draw", "tokens", *METRICS}
            and all(type(row[field]) is bool for field in METRICS)
            and type(row["tokens"]) is int
            and 0 < row["tokens"] <= row["cap"]
            and (not row["capped"] or row["tokens"] == row["cap"] and not row["parsed"])
            and (not row["correct"] or row["parsed"])
            and (not row["forced_close"] or row["tokens"] > row["cap"] - RESERVE)
            for row in rows
        )
    )
    if not valid:
        raise ValueError(f"Invalid saved sweep rows for case {case}")


@contextmanager
def gpu_runtime(native, work, gpu):
    bench = native.bench
    bench.runtime._gpu(gpu)
    with bench.devices.reserve_device(gpu):
        runtime_dir = work / f"runtime-{len(list(work.glob('runtime-*'))):03d}"
        torch, model, tokenizer, initial = bench.runtime._runtime(runtime_dir, gpu, False)
        bench.load_policy(torch, model, initial, bench.Policy("base", None))
        model.eval()
        yield torch, model, tokenizer


def run(args, native, plan, keys):
    output = args.output_dir.absolute()
    if output.resolve() != output:
        raise ValueError("Use a nonsymlink output directory")
    # Existing qualification trees are sources. The launcher owns the new output location.
    if (
        output in (QUALIFICATION, ENSEMBLE)
        or output.is_relative_to(QUALIFICATION)
        and any(
            output.is_relative_to(root)
            for root in (
                QUALIFICATION / "development",
                QUALIFICATION / "confirmation",
                DOSE,
                PILOT,
                *(
                    path.parent
                    for path in (ENSEMBLE / name for name in native.bench.SOURCES)
                    if path.parent != ENSEMBLE
                ),
            )
        )
    ):
        raise ValueError("Use a fresh output directory outside the archived inputs")
    state = output / ".p1-budget"
    state.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": VERSION,
        "source_sha256": file_sha(Path(__file__)),
        "archived_source_sha256": {**SOURCES, **native.bench.SOURCES},
        "plan_sha256": digest(plan),
        "keys_sha256": KEYS_SHA,
        "panel": args.panel,
        "caps": list(args.caps),
        "draws": DRAWS,
        "batch_size": args.batch_size,
        "shards": args.shards,
        "answer_reserve": RESERVE,
        "sampler": native.settings,
        "base_initial_sha256": native.bench.INITIAL,
        "revision": native.bench.native.REVISION,
    }
    manifest_path = state / "run.json"
    try:
        evidence._confirm(manifest_path, manifest)
    except FileExistsError:
        evidence._confirm(manifest_path, manifest)

    work = state / f"shard-{args.shard}"
    cases = plan[args.panel]
    with evidence._locked(work):
        evidence._confirm(
            work / "device.json", {"gpu_uuid": native.bench.devices.GPU_UUIDS[args.gpu]}
        )
        missing = []
        for offset, batch in blocks(cases, args.batch_size, args.shard, args.shards):
            pending = set()
            for case in batch:
                path = output / f"{case}.json"
                if path.exists():
                    validate_case(evidence._read(path), case, args.panel, args.caps)
                else:
                    pending.add(case)
            if pending:
                missing.append((offset, batch, pending))
        if missing:
            with gpu_runtime(native, work, args.gpu) as runtime:
                for offset, batch, pending in missing:
                    records = [keys[case] for case in batch]
                    for record in capture(
                        native, *runtime, args, plan["seed"], offset, records, pending
                    ):
                        case = record["case_id"]
                        validate_case(record, case, args.panel, args.caps)
                        evidence._save(output / f"{case}.json", record)
                        print(f"{args.panel} shard {args.shard}: saved {case}", flush=True)
    print(f"{args.panel} shard {args.shard}: complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--caps", type=int, nargs="+", choices=CAPS, default=CAPS)
    parser.add_argument("--gpu", type=int, choices=(0, 1), required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8, help="Prefix draws per batch")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= --shard < --shards")
    if args.batch_size < DRAWS or args.batch_size % DRAWS:
        parser.error("--batch-size must be a positive multiple of four draws")
    if len(set(args.caps)) != len(args.caps):
        parser.error("--caps must be distinct")
    plan, keys = load_plan(args.plan.absolute())
    run(args, decoder(), plan, keys)


if __name__ == "__main__":
    main()
