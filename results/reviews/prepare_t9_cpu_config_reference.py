"""Freeze one prospective CPU harness configuration before its byte matcher exists."""

import copy
import hashlib
import json
from pathlib import Path


def C(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode()


def hexify(value):
    if type(value) is float:
        return value.hex()
    if type(value) is dict:
        return {k: hexify(v) for k, v in value.items()}
    if type(value) is list:
        return [hexify(v) for v in value]
    return value


def main():
    model = dict(vocab_size=101, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=8, hidden_act="silu",
                 max_position_embeddings=4096, initializer_range=.02, rms_norm_eps=1e-6,
                 use_cache=True, tie_word_embeddings=True, rope_theta=10000., rope_scaling=None,
                 attention_bias=False, use_sliding_window=False, sliding_window=4096,
                 max_window_layers=28, layer_types=["full_attention"], attention_dropout=0.,
                 pad_token_id=0, eos_token_id=1, bos_token_id=None)
    actual = json.loads(Path("artifacts/t9-cpu-recovery/native-layouts-v1/report.json").read_bytes())
    assert C(model) == C(actual["model_config"])
    model["attention_implementation"] = "eager"
    generation_path = Path("results/reviews/t9_cpu_generation_token_authority_addendum.json")
    generation = json.loads(generation_path.read_bytes())["C1_C3_GenerationConfig_exact_overrides"]
    body = hexify({
        "schema_version": 2, "kind": "t9cpu_config_v2", "model": model,
        "lora": dict(r=2, alpha=4, dropout=0., target_modules=["q_proj", "v_proj"],
                     bias="none", task_type="CAUSAL_LM", init_lora_weights=True,
                     use_dora=False, use_rslora=False, lora_bias=False, modules_to_save=None,
                     test_initial_B=.15),
        "optimizer": dict(kind="AdamW", lr=.003, betas=[.9, .999], eps=1e-8, weight_decay=0.,
                          amsgrad=False, foreach=False, fused=False, maximize=False,
                          capturable=False, differentiable=False, decoupled_weight_decay=True,
                          parameter_groups=1, parameter_order="sorted_full_trainable_names"),
        "scheduler": dict(kind="StepLR", step_size=1, gamma=.8, last_epoch_constructor=-1),
        "grpo": dict(G=4, K_primary=1, K_barrier=2, B_max=8, max_prompt_tokens=1024,
                     scripted_completion_cap=256, sampled_completion_cap=8, train_updates=3,
                     gradient_accumulation_steps=1, steps_per_generation=1, num_iterations=1,
                     processes=1, asynchronous_rollouts=False, vllm=False, loss_type="grpo",
                     scale_rewards="group", epsilon=.2, importance_sampling_level="token",
                     temperature=1., beta=.04, beta_loss_controls=[0., .04], max_grad_norm=1.,
                     mask_truncated_completions=False, generation_config=generation,
                     generation_call_overrides=dict(disable_compile=True)),
        "tokenizer": dict(kind="ascii-wordlevel-v1", normalizer=None, split_pattern="[\\s\\S]",
                          split_behavior="isolated", decoder="Fuse", postprocessor=None,
                          special_tokens=dict(PAD=dict(text="<pad>", id=0),
                                              EOS=dict(text="<eos>", id=1),
                                              UNK=dict(text="<unk>", id=2)),
                          alphabet_codepoints=[9, 10, 13] + list(range(32, 127)),
                          first_character_id=3, vocab_size=101, prompt_padding_side="left",
                          completion_padding_side="right", decode_skip_special_tokens=True,
                          clean_up_tokenization_spaces=False, automatic_BOS_EOS=False),
        "seeds": dict(model=20261130, training=20261201, sampler=20261202),
    })
    root = Path("artifacts/t9-cpu-recovery/config-reference-v1")
    root.mkdir(exist_ok=False)
    profile_path = root / "profile.canonical.json"
    profile_path.write_bytes(C(body))
    vectors = []
    for index, runtime_hash in enumerate(("2" * 64, "3" * 64)):
        context = dict(protocol="t9cpu-config-context-v1",
                       source_sha256={"harness_source": "1" * 64},
                       runtime_sha256={"dependency_lock": runtime_hash})
        config = copy.deepcopy(body)
        config.update(source_sha256=context["source_sha256"], runtime_sha256=context["runtime_sha256"])
        raw = C(config)
        path = root / f"config-{index}.json"
        path.write_bytes(raw)
        vectors.append(dict(path=str(path), context=context, bytes=len(raw),
                            sha256=hashlib.sha256(raw).hexdigest(),
                            context_sha256=hashlib.sha256(b"t9cpu-config-context-v1\0" + C(context)).hexdigest()))
    report = dict(schema_version=1, scope="Fixed prospective CPU harness configuration only; no native execution gate",
                  generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                [generation_path, Path("results/reviews/t9a_cpu_compatibility_recovery_design_v2.json"),
                                 Path("artifacts/t9-cpu-recovery/native-layouts-v1/report.json")]},
                  profile_path=str(profile_path), profile_bytes=len(C(body)),
                  profile_sha256=hashlib.sha256(C(body)).hexdigest(), vectors=vectors,
                  source_runtime_claims="Dummy expected labels/hashes only; no filesystem attestation/execution authority",
                  native_model_or_restoration_calls=0, production_rows=False)
    with Path("results/reviews/t9_cpu_config_reference.json").open("x") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(profile_bytes=report["profile_bytes"], profile_sha256=report["profile_sha256"], vectors=2)))


if __name__ == "__main__":
    main()
