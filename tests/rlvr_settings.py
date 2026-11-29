"""Portable generation settings for CPU-only RLVR fixture tests."""


def synthetic_t14_settings(config: str = "T14") -> dict[str, object]:
    assert config == "T14"
    return {
        "eos_token_id": [151645, 151643],
        "pad_token_id": 151643,
        "max_new_tokens": 4096,
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.95,
        "do_sample": True,
        "num_beams": 1,
        "use_cache": True,
    }
