"""Independent literal struct-packed tensor vectors, before parser implementation."""

import hashlib
import json
import struct
from pathlib import Path


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode()


def file_bytes(header, payload):
    # Literal header text is independent of any product serializer/parser.
    padded = header + b" " * ((-len(header)) % 8)
    return struct.pack("<Q", len(padded)) + padded + payload


def expectation(name, dtype, shape, rule, step=None):
    return dict(name=name, dtype=dtype, shape=shape, value_rule=rule,
                exact_step=step, zero_ranges=[])


def synthetic(tensors):
    return dict(protocol="t9cpu-tensor-layout-v1", purpose="synthetic_parser_test",
        role="synthetic", tensors=tensors, equal_pairs=[], logical_step=None,
        B=None, P=None, C=None, generation_mode=None)


def main():
    root = Path("artifacts/t9-cpu-recovery/tensor-reference-v1")
    root.mkdir(exist_ok=False)
    alpha = struct.pack("<ff", 1.0, -0.0)
    mask = struct.pack("<qq", 1, 0)
    header = b'{"alpha":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"mask":{"dtype":"I64","shape":[2],"data_offsets":[8,24]}}'
    reversed_header = b'{"mask":{"data_offsets":[0,16],"shape":[2],"dtype":"I64"},"alpha":{"data_offsets":[16,24],"shape":[2],"dtype":"F32"}}'
    layout = synthetic([expectation("alpha", "F32", [2], "finite"),
                        expectation("mask", "I64", [2], "binary_mask")])
    semantic_rows = [dict(name="alpha", dtype="F32", shape=[2], data_sha256=sha(alpha)),
                     dict(name="mask", dtype="I64", shape=[2], data_sha256=sha(mask))]
    semantic_sha = sha(b"t9cpu-tensor-semantic-v1\0" + canonical(semantic_rows))
    vectors = []

    def add(name, raw, expected_layout, accepted, expected_semantic=None, rejection=None):
        with (root / (name + ".safetensors")).open("xb") as stream:
            stream.write(raw)
        vectors.append(dict(name=name, path=str(root/(name+".safetensors")), bytes=len(raw),
            sha256=sha(raw), expected_layout=expected_layout, expected_accept=accepted,
            expected_semantic_sha256=expected_semantic, rejection_class=rejection))

    a = file_bytes(header, alpha + mask)
    b = file_bytes(reversed_header, mask + alpha)
    assert a != b and sha(a) != sha(b)
    add("same_values_order_a", a, layout, True, semantic_sha)
    add("same_values_order_b", b, layout, True, semantic_sha)
    empty_layout = dict(protocol="t9cpu-tensor-layout-v1", purpose="prospective_tiny",
        role="optimizer", tensors=[], equal_pairs=[], logical_step=0,
        B=None, P=None, C=None, generation_mode=None)
    add("empty_genesis_optimizer", file_bytes(b"{}", b""), empty_layout, True,
        sha(b"t9cpu-tensor-semantic-v1\0" + canonical([])))
    scalar_header = b'{"step":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}'
    scalar = struct.pack("<f", 2.0)
    scalar_rows = [dict(name="step", dtype="F32", shape=[], data_sha256=sha(scalar))]
    add("scalar_step_two", file_bytes(scalar_header, scalar),
        synthetic([expectation("step", "F32", [], "exact_step", 2)]), True,
        sha(b"t9cpu-tensor-semantic-v1\0" + canonical(scalar_rows)))
    add("nan_value", file_bytes(header, struct.pack("<I", 0x7FC00000) + alpha[4:] + mask),
        layout, False, rejection="nonfinite_value")
    add("invalid_binary_mask", file_bytes(header, alpha + struct.pack("<qq", 2, 0)),
        layout, False, rejection="value_range")
    bad_shape = header.replace(b'"shape":[2]', b'"shape":[true]', 1)
    add("bool_dimension", file_bytes(bad_shape, alpha + mask), layout, False,
        rejection="strict_header_type")
    add("hole_in_payload", file_bytes(header.replace(b'[8,24]', b'[12,28]'),
        alpha + b"HOLE" + mask), layout, False, rejection="payload_partition")
    parent = Path("results/reviews/t9_cpu_leaf_validation_stage_design.json")
    spec = Path("results/reviews/t9_cpu_s1a_tensor_parser_addendum.json")
    design = json.loads(parent.read_bytes())
    layouts = {name: design["tensor_roles"][name]["keys_shapes"]
               for name in ["base.safetensors", "adapter.safetensors"]}
    result = dict(schema_version=1, scope="Synthetic byte/layout vectors only; no tensor runtime/model",
        parser_design_sha256=sha(spec.read_bytes()), parent_design_sha256=sha(parent.read_bytes()),
        preparation_source_sha256=sha(Path(__file__).read_bytes()), vectors=vectors,
        semantic_order_a_and_b=semantic_rows, prospective_named_keys_shapes=layouts,
        named_layouts_sha256=sha(canonical(layouts)), actual_model_layout_compatibility=False,
        model_GPU_calls=0, production_rows=False)
    out = Path("results/reviews/t9_cpu_tensor_reference.json")
    with out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(path=str(out), sha256=sha(out.read_bytes()), vectors=len(vectors),
                         equivalent_semantic_sha256=semantic_sha)))


if __name__ == "__main__":
    main()
