"""Literal token-authority edge vectors; no native tokenizer/model implementation."""

import hashlib
import json
from pathlib import Path


def C(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def main():
    design = Path("results/reviews/t9_cpu_c1_trainer_design_v2.json")
    spec = json.loads(design.read_bytes())
    alphabet = [9, 10, 13] + list(range(32, 127))
    lookup = {chr(code): index + 3 for index, code in enumerate(alphabet)}
    assert lookup["A"] == 39 and lookup["B"] == 40
    prompt = spec["public_task"]["prompt_ascii"]
    assert len(prompt) == spec["public_task"]["prompt_bytes"] == 1618
    assert prompt.isascii() and not any(t in prompt for t in ("<pad>", "<eos>", "<unk>"))
    prompt_ids = [lookup[ch] for ch in prompt]
    positives = [
        ("internal_PAD_UNK_then_EOS", [39, 0, 40, 2, 1, 0], [39, 0, 40, 2, 1], [1, 1, 1, 1, 1, 0], "AB", "eos", False),
        ("EOS_first", [1, 0, 0, 0, 0, 0, 0, 0], [1], [1, 0, 0, 0, 0, 0, 0, 0], "", "eos", False),
        ("EOS_at_cap", [39, 40, 39, 40, 39, 40, 39, 1], [39, 40, 39, 40, 39, 40, 39, 1], [1] * 8, "ABABABA", "eos", False),
        ("last_PAD_without_EOS", [39, 0, 40, 2, 39, 40, 39, 0], [39, 0, 40, 2, 39, 40, 39, 0], [1] * 8, "ABABA", "length", True),
        ("all_special_without_EOS", [0, 2, 0, 2, 0, 2, 0, 2], [0, 2, 0, 2, 0, 2, 0, 2], [1] * 8, "", "length", True),
        ("same_raw_short_tokens", [39, 1], [39, 1], [1, 1], "A", "eos", False),
        ("same_raw_more_tokens", [39, 2, 1], [39, 2, 1], [1, 1, 1], "A", "eos", False),
    ]
    vectors = []
    for name, original, effective, mask, raw, termination, truncated in positives:
        vectors.append(dict(name=name, rectangular_row=original, expected_accept=True,
                            effective_ids=effective, generated_length=len(effective), completion_mask=mask,
                            raw_ascii=raw, raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                            termination=termination, truncated=truncated))
    for name, ids, reason in [
        ("non_PAD_tail_after_EOS", [39, 1, 40, 0], "non_padding_after_eos"),
        ("short_without_EOS", [39, 40], "incomplete_generation"),
        ("no_generated_tokens", [], "incomplete_generation"),
        ("token_id_out_of_vocab", [101, 1], "token_type_or_range"),
        ("negative_token_id", [-1, 1], "token_type_or_range"),
        ("bool_token_id", [True, 1], "token_type_or_range"),
        ("over_cap", [39] * 9, "completion_length_bound"),
    ]:
        vectors.append(dict(name=name, rectangular_row=ids, expected_accept=False, expected_reason=reason))
    root = Path("artifacts/t9-cpu-recovery/c1-token-reference-v1")
    root.mkdir(exist_ok=False)
    path = root / "prompt-ids.canonical.json"
    path.write_bytes(C(prompt_ids))
    report = dict(schema_version=1, protocol="t9cpu-c1-token-authority-reference-v1",
                  scope="Literal metadata edge cases only; not native tokenizer/generator/replay evidence",
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  design_sha256=hashlib.sha256(design.read_bytes()).hexdigest(),
                  prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                  prompt_token_count=1618, prompt_ids_path=str(path),
                  prompt_ids_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  alphabet_codepoints=alphabet, token_ids=dict(PAD=0, EOS=1, UNK=2, A=39, B=40),
                  max_new_tokens=8, vectors=vectors,
                  note="Mask includes actual generated PAD/UNK beforeEOS. Raw drops0/1/2 and is deliberately lossy; same raw does not permit slot/token merging. PostEOS tail must be knownPAD0. NoEOS row must hit8token cap.",
                  native_calls=False, production_rows=False)
    with Path("results/reviews/t9_cpu_c1_token_reference.json").open("x") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(vectors=14, positives=7, negatives=7, prompt_tokens=1618)))


if __name__ == "__main__":
    main()
