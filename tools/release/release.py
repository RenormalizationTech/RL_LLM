"""Verify local T13 bundles or publish and anonymously replay a reviewed Hub revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

PAYLOAD = frozenset(
    {
        "LICENSE",
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "fixture.json",
        "inference.py",
        "provenance.json",
        "requirements.txt",
    }
)
NAMESPACE = "RenormalizationTech"
REPOS = {f"{NAMESPACE}/Qwen3-14B-CMT-{kind}" for kind in ("RLVR", "RLAIF")}
BASE = "Qwen/Qwen3-14B"
BASE_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def check_revision(revision):
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        raise ValueError("A full lowercase Hub commit SHA is required")
    return revision


def read_manifest(path, expected_sha):
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha) or sha(path) != expected_sha:
        raise ValueError("Manifest bytes do not match the reviewed SHA-256")
    manifest = read(path)
    if (
        manifest["schema_version"] != 1
        or manifest["repo_id"] not in REPOS
        or manifest["private"] is not False
        or set(manifest["files"]) != PAYLOAD
    ):
        raise ValueError("Invalid public T13 payload manifest")
    return manifest


def check_files(folder, files):
    for name, record in files.items():
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("Only flat manifest filenames are supported")
        path = folder / name
        if path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
            raise ValueError(f"File size or SHA-256 differs: {name}")


def check_payload(folder, manifest):
    check_files(folder, manifest["files"])
    for name in ("fixture.json", "provenance.json"):
        record = read(folder / name)
        if (
            record["repo_id"] != manifest["repo_id"]
            or record["semantic_tensor_sha256"] != manifest["semantic_tensor_sha256"]
        ):
            raise ValueError("Adapter and provenance do not match the reviewed manifest")
    base = read(folder / "provenance.json")["base"]
    if (base["repo_id"], base["revision"]) != (BASE, BASE_REVISION):
        raise ValueError("Base repository or immutable revision differs")
    return base


def expected_names(info):
    return {s.rfilename for s in info.siblings} - {".gitattributes"}


def replay(folder, snapshot, output, expected):
    # Import reviewed bytes from the release package after checking every file.
    import importlib.util

    spec = importlib.util.spec_from_file_location("t13_release_inference", folder / "inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.replay(folder, snapshot, output, expected)


def verify_local(args, manifest):
    check_payload(args.bundle, manifest)
    args.clean_dir.mkdir(mode=0o700)
    for name in sorted(PAYLOAD):
        shutil.copyfile(args.bundle / name, args.clean_dir / name)
    base = check_payload(args.clean_dir, manifest)
    check_files(args.base_snapshot, base["files"])
    replay(args.clean_dir, args.base_snapshot, args.output, args.expected)


def publish(args, manifest):
    from huggingface_hub import CommitOperationAdd, HfApi, get_token

    check_payload(args.bundle, manifest)
    if args.output.exists():
        raise FileExistsError(args.output)
    receipt = read(args.local_receipt)
    if (
        receipt["repo_id"],
        receipt["semantic_tensor_sha256"],
        receipt["fixture_sha256"],
        receipt["base_model"],
        receipt["base_revision"],
        set(receipt["runs"]),
    ) != (
        manifest["repo_id"],
        manifest["semantic_tensor_sha256"],
        hashlib.sha256(
            json.dumps(
                read(args.bundle / "fixture.json"),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest(),
        BASE,
        BASE_REVISION,
        {"direct", "reserved"},
    ):
        raise ValueError("This payload has no matching reviewed local GPU replay receipt")
    token = get_token()
    if not token:
        raise ValueError("Authenticate using HF_TOKEN or the local Hugging Face credential store")
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=payload)
        for name, payload in frozen_payload(args.bundle, manifest)
    ]
    api = HfApi(endpoint="https://huggingface.co", token=token)
    repo = manifest["repo_id"]
    if not args.resume_empty:
        api.create_repo(repo_id=repo, repo_type="model", private=False, exist_ok=False)
    head = api.model_info(repo, revision="main", files_metadata=True)
    if head.private is not False or expected_names(head):
        raise ValueError("Publication requires a public repository with no existing payload")
    commit = api.create_commit(
        repo_id=repo,
        repo_type="model",
        revision="main",
        parent_commit=check_revision(head.sha),
        operations=operations,
        commit_message="Publish reviewed CMT LoRA adapter",
    )
    revision = check_revision(commit.oid)
    write_new(
        args.output,
        {
            "repo_id": repo,
            "revision": revision,
            "private": False,
            "url": f"https://huggingface.co/{repo}/tree/{revision}",
            "manifest_sha256": args.manifest_sha256,
            "status": "uploaded_pending_clean_verification",
        },
    )
    print(f"{repo} {revision} uploaded. Run verify-public with this revision.", flush=True)


def frozen_payload(folder, manifest):
    """Pass the exact checked bytes to the Hub SDK, independent of later disk edits."""
    for name, record in sorted(manifest["files"].items()):
        content = (folder / name).read_bytes()
        if (
            len(content) != record["bytes"]
            or hashlib.sha256(content).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"Reviewed bytes changed: {name}")
        yield name, content


def verify_public(args, manifest):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import HfApi, snapshot_download

    revision = check_revision(args.revision)
    repo = manifest["repo_id"]
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.expected.is_file():
        raise FileNotFoundError(args.expected)
    args.clean_dir.mkdir(mode=0o700)
    api = HfApi(endpoint="https://huggingface.co", token=False)
    info = api.model_info(repo, revision=revision, files_metadata=True, token=False)
    if info.sha != revision or info.private is not False or expected_names(info) != PAYLOAD:
        raise ValueError("Public pinned commit does not expose the reviewed file set")
    common = {"token": False, "endpoint": "https://huggingface.co"}
    bundle = Path(
        snapshot_download(
            repo,
            revision=revision,
            cache_dir=args.clean_dir / "adapter",
            allow_patterns=sorted(PAYLOAD),
            **common,
        )
    )
    base = check_payload(bundle, manifest)
    snapshot = getattr(args, "base_snapshot", None) or Path(
        snapshot_download(
            BASE,
            revision=BASE_REVISION,
            cache_dir=args.clean_dir / "base",
            allow_patterns=sorted(base["files"]),
            **common,
        )
    )
    check_files(snapshot, base["files"])
    runtime_receipt = args.clean_dir / "runtime.json"
    replay(bundle, snapshot, runtime_receipt, args.expected)
    write_new(
        args.output,
        {
            "repo_id": repo,
            "revision": revision,
            "url": f"https://huggingface.co/{repo}/tree/{revision}",
            "manifest_sha256": args.manifest_sha256,
            "runtime_receipt": read(runtime_receipt),
            "files": manifest["files"],
            "base": base,
            "status": "anonymous_clean_reload_verified",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify-local", "publish", "verify-public"):
        sub = commands.add_parser(name)
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--manifest-sha256", required=True)
        sub.add_argument("--output", type=Path, required=True)
        if name in ("verify-local", "publish"):
            sub.add_argument("--bundle", type=Path, required=True)
        if name in ("verify-local", "verify-public"):
            sub.add_argument("--clean-dir", type=Path, required=True)
            sub.add_argument("--expected", type=Path, required=name == "verify-public")
        if name == "verify-local":
            sub.add_argument("--base-snapshot", type=Path, required=True)
        if name == "publish":
            sub.add_argument("--local-receipt", type=Path, required=True)
            sub.add_argument("--resume-empty", action="store_true")
        if name == "verify-public":
            sub.add_argument("--revision", required=True)
            sub.add_argument("--base-snapshot", type=Path, help="Reuse a SHA-256 checked Qwen base")
    args = parser.parse_args()
    manifest = read_manifest(args.manifest, args.manifest_sha256)
    {"verify-local": verify_local, "publish": publish, "verify-public": verify_public}[
        args.command
    ](args, manifest)


if __name__ == "__main__":
    main()
