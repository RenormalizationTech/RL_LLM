"""Exact fixed-profile configuration bytes, never runtime/source attestation."""

import json
import re
from dataclasses import dataclass, field

from tools.t9_cpu_recovery.contracts import canonical, file_ref, require, sha, validate_ref

CONFIG_BYTES = 65536
PROFILE_SHA256 = "8b1109cdcea58dbdaf7dfc92f55e88ead9673b5b394a42eb07f6374d77409a46"
PROFILE = (
    b'{"grpo":{"B_max":8,"G":4,"K_barrier":2,"K_primary":1,"asynchronous_rollouts":fal'
    b'se,"beta":"0x1.47ae147ae147bp-5","beta_loss_controls":["0x0.0p+0","0x1.47ae147ae'
    b'147bp-5"],"epsilon":"0x1.999999999999ap-3","generation_call_overrides":{"disable'
    b'_compile":true},"generation_config":{"bad_words_ids":null,"begin_suppress_tokens'
    b'":null,"bos_token_id":null,"cache_config":null,"cache_implementation":"dynamic",'
    b'"constraints":null,"do_sample":true,"encoder_repetition_penalty":"0x1.0000000000'
    b'000p+0","eos_token_id":1,"epsilon_cutoff":"0x0.0p+0","eta_cutoff":"0x0.0p+0","fo'
    b'rce_words_ids":null,"forced_bos_token_id":null,"forced_eos_token_id":null,"guida'
    b'nce_scale":null,"max_new_tokens":8,"max_time":null,"min_length":0,"min_new_token'
    b's":0,"min_p":null,"no_repeat_ngram_size":0,"num_beam_groups":1,"num_beams":1,"nu'
    b'm_return_sequences":1,"output_attentions":false,"output_hidden_states":false,"ou'
    b'tput_logits":false,"output_scores":false,"pad_token_id":0,"remove_invalid_values'
    b'":false,"renormalize_logits":false,"repetition_penalty":"0x1.0000000000000p+0","'
    b'return_dict_in_generate":false,"return_legacy_cache":null,"sequence_bias":null,"'
    b'stop_strings":null,"suppress_tokens":null,"temperature":"0x1.0000000000000p+0","'
    b'token_healing":false,"top_k":0,"top_p":"0x1.0000000000000p+0","typical_p":"0x1.0'
    b'000000000000p+0","use_cache":true,"watermarking_config":null},"gradient_accumula'
    b'tion_steps":1,"importance_sampling_level":"token","loss_type":"grpo","mask_trunc'
    b'ated_completions":false,"max_grad_norm":"0x1.0000000000000p+0","max_prompt_token'
    b's":1024,"num_iterations":1,"processes":1,"sampled_completion_cap":8,"scale_rewar'
    b'ds":"group","scripted_completion_cap":256,"steps_per_generation":1,"temperature"'
    b':"0x1.0000000000000p+0","train_updates":3,"vllm":false},"kind":"t9cpu_config_v2"'
    b',"lora":{"alpha":4,"bias":"none","dropout":"0x0.0p+0","init_lora_weights":true,"'
    b'lora_bias":false,"modules_to_save":null,"r":2,"target_modules":["q_proj","v_proj'
    b'"],"task_type":"CAUSAL_LM","test_initial_B":"0x1.3333333333333p-3","use_dora":fa'
    b'lse,"use_rslora":false},"model":{"attention_bias":false,"attention_dropout":"0x0'
    b'.0p+0","attention_implementation":"eager","bos_token_id":null,"eos_token_id":1,"'
    b'head_dim":8,"hidden_act":"silu","hidden_size":32,"initializer_range":"0x1.47ae14'
    b'7ae147bp-6","intermediate_size":64,"layer_types":["full_attention"],"max_positio'
    b'n_embeddings":4096,"max_window_layers":28,"num_attention_heads":4,"num_hidden_la'
    b'yers":1,"num_key_value_heads":2,"pad_token_id":0,"rms_norm_eps":"0x1.0c6f7a0b5ed'
    b'8dp-20","rope_scaling":null,"rope_theta":"0x1.3880000000000p+13","sliding_window'
    b'":4096,"tie_word_embeddings":true,"use_cache":true,"use_sliding_window":false,"v'
    b'ocab_size":101},"optimizer":{"amsgrad":false,"betas":["0x1.ccccccccccccdp-1","0x'
    b'1.ff7ced916872bp-1"],"capturable":false,"decoupled_weight_decay":true,"different'
    b'iable":false,"eps":"0x1.5798ee2308c3ap-27","foreach":false,"fused":false,"kind":'
    b'"AdamW","lr":"0x1.89374bc6a7efap-9","maximize":false,"parameter_groups":1,"param'
    b'eter_order":"sorted_full_trainable_names","weight_decay":"0x0.0p+0"},"scheduler"'
    b':{"gamma":"0x1.999999999999ap-1","kind":"StepLR","last_epoch_constructor":-1,"st'
    b'ep_size":1},"schema_version":2,"seeds":{"model":20261130,"sampler":20261202,"tra'
    b'ining":20261201},"tokenizer":{"alphabet_codepoints":[9,10,13,32,33,34,35,36,37,3'
    b"8,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,"
    b"65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91"
    b",92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113"
    b',114,115,116,117,118,119,120,121,122,123,124,125,126],"automatic_BOS_EOS":false,'
    b'"clean_up_tokenization_spaces":false,"completion_padding_side":"right","decode_s'
    b'kip_special_tokens":true,"decoder":"Fuse","first_character_id":3,"kind":"ascii-w'
    b'ordlevel-v1","normalizer":null,"postprocessor":null,"prompt_padding_side":"left"'
    b',"special_tokens":{"EOS":{"id":1,"text":"<eos>"},"PAD":{"id":0,"text":"<pad>"},"'
    b'UNK":{"id":2,"text":"<unk>"}},"split_behavior":"isolated","split_pattern":"[\\\\s\\'
    b'\\S]","vocab_size":101}}'
)


def _pins(value):
    require(type(value) is tuple and 1 <= len(value) <= 32, "Pin tuple bound")
    copied = []
    for pair in value:
        require(type(pair) is tuple and len(pair) == 2, "Pin pair required")
        name, digest = pair
        require(
            type(name) is str
            and 1 <= len(name) <= 128
            and name.isascii()
            and re.fullmatch(r"[A-Za-z0-9_./-]+", name) is not None,
            "Pin label bound",
        )
        require(
            type(digest) is str and re.fullmatch(r"[a-f0-9]{64}", digest) is not None,
            "Pin SHA256 required",
        )
        copied.append((name, digest))
    names = tuple(name for name, _ in copied)
    require(names == tuple(sorted(set(names))), "Sorted unique pin labels required")
    return tuple(copied)


@dataclass(frozen=True, slots=True)
class FrozenConfigContext:
    protocol: str
    source_pins: tuple[tuple[str, str], ...]
    runtime_pins: tuple[tuple[str, str], ...]

    def __post_init__(self):
        require(
            type(self.protocol) is str and self.protocol == "t9cpu-config-context-v1",
            "Config context protocol",
        )
        _pins(self.source_pins)
        _pins(self.runtime_pins)


def _own_context(context):
    require(type(context) is FrozenConfigContext, "Exact config context required")
    return FrozenConfigContext(
        context.protocol, _pins(context.source_pins), _pins(context.runtime_pins)
    )


def _context_digest(context):
    return sha(
        b"t9cpu-config-context-v1\0"
        + canonical(
            dict(
                protocol=context.protocol,
                source_sha256=dict(context.source_pins),
                runtime_sha256=dict(context.runtime_pins),
            )
        )
    )


def expected_config_bytes(context):
    """Build fresh bytes from the sole fixed profile and external provenance expectations."""
    owned = _own_context(context)
    require(
        type(PROFILE) is bytes and len(PROFILE) == 4023 and sha(PROFILE) == PROFILE_SHA256,
        "Fixed profile integrity",
    )
    # Only the embedded reviewed constant is decoded, never untrusted configuration bytes.
    value = json.loads(PROFILE)
    value.update(source_sha256=dict(owned.source_pins), runtime_sha256=dict(owned.runtime_pins))
    raw = canonical(value)
    require(len(raw) <= CONFIG_BYTES, "Expected config byte bound")
    return raw


@dataclass(frozen=True, slots=True)
class ValidatedConfigLeaf:
    protocol: str
    raw: bytes
    file_bytes: int
    file_sha256: str
    profile_sha256: str
    context_sha256: str
    runtime_compatibility_unassessed: bool = field(default=True, init=False)
    restore_authorized: bool = field(default=False, init=False)
    training_authorized: bool = field(default=False, init=False)
    G4_proof_verified: bool = field(default=False, init=False)


def validate_config_bytes(raw, expected_file_ref, context):
    """Hash first, then match exact expected bytes without decoding the supplied payload."""
    require(type(raw) is bytes and 0 < len(raw) <= CONFIG_BYTES, "Config byte bound")
    require(
        type(expected_file_ref) is dict and len(expected_file_ref) == 2,
        "Expected file reference required",
    )
    ref = expected_file_ref.copy()
    validate_ref(ref, limit=CONFIG_BYTES)
    require(file_ref(raw) == ref, "Config file identity mismatch")
    owned = _own_context(context)
    require(raw == expected_config_bytes(owned), "Fixed configuration mismatch")
    return ValidatedConfigLeaf(
        "t9cpu-validated-config-bytes-v1",
        raw,
        len(raw),
        ref["sha256"],
        PROFILE_SHA256,
        _context_digest(owned),
    )
