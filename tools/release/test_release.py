"""Offline checks for the release decoder and pinned transport workflow."""

from types import SimpleNamespace
from unittest.mock import Mock

import huggingface_hub
import pytest

from tools.release import inference, release


def test_reserved_force_close_charges_the_budget(monkeypatch):
    monkeypatch.setattr(inference, "render", lambda *_: [100])
    calls = []

    def sample(_model, context, budget, seed):
        calls.append((context.copy(), budget, seed))
        return [999] * budget if seed == 11 else [151645]

    monkeypatch.setattr(inference, "sample", sample)
    tokenizer = SimpleNamespace(
        encode=lambda text, **_: {
            "<think>": [100],
            "</think>": [101],
            "</think>\n\n": [101, 102],
        }[text],
        decode=lambda ids, **_: str(len(ids)),
    )
    row = inference.complete(None, tokenizer, "prompt", "reserved", 11, 22)
    assert [x[1:] for x in calls] == [(2816, 11), (254, 22)]
    assert calls[1][0][-2:] == [101, 102]
    assert (row["generated_tokens"], row["forced_close_tokens"], row["capped"]) == (2819, 2, False)


def test_early_eos_skips_tail_and_direct_disables_thinking(monkeypatch):
    rendered = []
    monkeypatch.setattr(inference, "render", lambda *args: rendered.append(args[-1]) or [99])

    sampler = Mock(return_value=[151645])
    monkeypatch.setattr(inference, "sample", sampler)
    tokenizer = SimpleNamespace(decode=lambda *_args, **_kw: "")
    for mode in ("direct", "reserved"):
        result = inference.complete(None, tokenizer, "prompt", mode, 11, 22)
        assert result["generated_tokens"] == 1
        assert result["forced_close_tokens"] == 0
        assert result["capped"] is False
    assert rendered == [False, True]
    assert [call.args[2] for call in sampler.call_args_list] == [128, 2816]


def test_reserved_does_not_insert_close_after_existing_close():
    tokenizer = SimpleNamespace(
        encode=lambda text, **_: {
            "<think>": [100],
            "</think>": [101],
            "</think>\n\n": [101, 102],
        }[text]
    )
    assert inference.reserve_tail(tokenizer, [100, 42, 101]) == []
    assert inference.reserve_tail(tokenizer, [100, 42, 101, 100]) == [101, 102]


@pytest.fixture
def packaged(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    repo = "RenormalizationTech/Qwen3-14B-CMT-RLAIF"
    identity = "a" * 64
    base_cache = tmp_path / "prepared-base"
    base_cache.mkdir()
    (base_cache / "config.json").write_bytes(b"base config")
    files = {"config.json": {"bytes": 11, "sha256": release.sha(base_cache / "config.json")}}
    base = {"repo_id": release.BASE, "revision": release.BASE_REVISION, "files": files}
    for name in release.PAYLOAD:
        (bundle / name).write_bytes(b"fixture")
    for name in ("fixture.json", "provenance.json"):
        (bundle / name).unlink()
        release.write_new(
            bundle / name,
            {
                "repo_id": repo,
                "semantic_tensor_sha256": identity,
                "base": base,
            },
        )
    manifest = {
        "schema_version": 1,
        "repo_id": repo,
        "private": False,
        "semantic_tensor_sha256": identity,
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": release.sha(p)} for p in bundle.iterdir()
        },
    }
    receipt = tmp_path / "local-receipt.json"
    release.write_new(
        receipt,
        {
            "repo_id": repo,
            "semantic_tensor_sha256": identity,
            "fixture_sha256": inference.digest(release.read(bundle / "fixture.json")),
            "base_model": release.BASE,
            "base_revision": release.BASE_REVISION,
            "runs": {"direct": "fixture", "reserved": "fixture"},
        },
    )
    return bundle, manifest, receipt, base_cache


def test_publish_uses_only_reviewed_bytes_and_pins_parent(packaged, tmp_path, monkeypatch):
    bundle, manifest, receipt, _ = packaged
    (bundle / "private-log.txt").write_text("never upload")
    parent, revision = "b" * 40, "c" * 40
    api = Mock()
    api.model_info.return_value = SimpleNamespace(
        private=False,
        sha=parent,
        siblings=[SimpleNamespace(rfilename=".gitattributes")],
    )
    api.create_commit.return_value = SimpleNamespace(oid=revision)
    monkeypatch.setattr(huggingface_hub, "HfApi", Mock(return_value=api))
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "test-only")
    args = SimpleNamespace(
        output=tmp_path / "uploaded.json",
        manifest_sha256="d" * 64,
        bundle=bundle,
        local_receipt=receipt,
        resume_empty=False,
    )
    release.publish(args, manifest)
    assert release.read(args.output)["revision"] == revision
    request = api.create_commit.call_args.kwargs
    assert request["parent_commit"] == parent
    assert {op.path_in_repo: op.path_or_fileobj for op in request["operations"]} == {
        name: (bundle / name).read_bytes() for name in release.PAYLOAD
    }
    api.reset_mock()
    api.model_info.return_value = SimpleNamespace(
        private=False,
        siblings=[SimpleNamespace(rfilename="existing-file")],
    )
    args.resume_empty = True
    args.output = tmp_path / "unwritten.json"
    with pytest.raises(ValueError, match="no existing payload"):
        release.publish(args, manifest)
    api.create_commit.assert_not_called()


def test_anonymous_download_pins_adapter_and_base_and_reloads(packaged, tmp_path, monkeypatch):
    bundle, manifest, receipt, base_cache = packaged
    revision = "e" * 40
    fake_api = Mock()
    fake_api.model_info.return_value = SimpleNamespace(
        sha=revision,
        private=False,
        siblings=[SimpleNamespace(rfilename=name) for name in manifest["files"]],
    )
    monkeypatch.setattr(huggingface_hub, "HfApi", Mock(return_value=fake_api))
    snapshot_download = Mock(side_effect=[str(bundle), str(base_cache)])
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    runner = Mock(
        side_effect=lambda _folder, _base, output, expected: release.write_new(
            output, release.read(expected)
        )
    )
    monkeypatch.setattr(release, "replay", runner)
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    args = SimpleNamespace(
        output=tmp_path / "public-verification.json",
        revision=revision,
        clean_dir=tmp_path / "empty-cache",
        expected=receipt,
        manifest_sha256="f" * 64,
    )
    release.verify_public(args, manifest)
    assert fake_api.model_info.call_args.kwargs["token"] is False
    for call, expected in zip(
        snapshot_download.call_args_list,
        (revision, release.BASE_REVISION),
        strict=True,
    ):
        assert call.kwargs["revision"] == expected
        assert call.kwargs["token"] is False
        assert call.kwargs["cache_dir"].parent == args.clean_dir
    runner.assert_called_once()
    assert release.read(args.output)["status"] == "anonymous_clean_reload_verified"


def test_manifest_pin_and_altered_file_fail_closed(packaged, tmp_path):
    bundle, manifest, _, _ = packaged
    path = tmp_path / "manifest.json"
    release.write_new(path, manifest)
    with pytest.raises(ValueError, match="match the reviewed"):
        release.read_manifest(path, "0" * 64)
    assert release.read_manifest(path, release.sha(path)) == manifest
    (bundle / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        release.check_payload(bundle, manifest)
