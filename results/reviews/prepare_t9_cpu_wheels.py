"""Copy/hash existing CPU wheels and fetch only the missing pinned public bytes."""

import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path


def main():
    approval_path = Path("results/reviews/t9_cpu_wheel_preparation_approval_v2.json")
    approval = json.loads(approval_path.read_bytes())
    for p, expected in approval["inputs_sha256"].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == expected, p
    audit = json.loads(Path("results/reviews/t9_cpu_cached_wheel_audit.json").read_bytes())
    root = Path("artifacts/t9-cpu-recovery/wheels-v2")
    root.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + approval["total_wall_seconds"]
    results = []
    for name, item in audit["wheels"].items():
        assert time.monotonic() < deadline
        assert Path(name).name == name and name.endswith(".whl")
        assert item["sha256"] == approval["expected_hashes"][name]
        url = urllib.parse.urlsplit(item["url"])
        assert url.scheme == "https" and url.hostname in approval["allowed_hosts"]
        assert not url.username and not url.password and not url.query and not url.fragment
        final, partial = root / name, root / (name + ".partial")
        prior = Path("artifacts/t9-cpu-recovery/wheels-v1") / name
        mode = "prior_pinned_copy" if prior.is_file() else (
            "cached_copy" if item["paths"] else "pinned_public_download")
        intent = dict(name=name, mode=mode, expected_sha256=item["sha256"])
        (root / (name + ".intent.json")).write_text(json.dumps(intent) + "\n")
        if prior.is_file():
            stream = prior.open("rb")
        elif item["paths"]:
            stream = Path(item["paths"][0]["path"]).open("rb")
        else:
            stream = urllib.request.urlopen(item["url"], timeout=60)
            actual_url = urllib.parse.urlsplit(stream.url)
            assert actual_url.scheme == "https" and actual_url.hostname in approval["allowed_hosts"]
        result, size = hashlib.sha256(), 0
        with stream, partial.open("xb") as out:
            while chunk := stream.read(1048576):
                assert time.monotonic() < deadline
                size += len(chunk)
                assert size <= approval["wheel_bytes_max_each"]
                out.write(chunk)
                result.update(chunk)
        assert size > 0 and result.hexdigest() == item["sha256"], name
        partial.rename(final)
        results.append(dict(name=name, mode=mode, bytes=size, sha256=result.hexdigest()))
        print(json.dumps(results[-1]), flush=True)
    record = dict(status="passed", wheels=results,
        approval_sha256=hashlib.sha256(approval_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        expected_count=49, verified_count=len(results), models_loaded=False,
        environment_install=False, GPU_calls=0)
    assert len(results) == 49
    with Path("results/reviews/t9_cpu_wheel_preparation.json").open("x") as out:
        json.dump(record, out, indent=2)
        out.write("\n")
    print("All49 pinned CPU wheels prepared; no installation or model execution", flush=True)


if __name__ == "__main__":
    main()
