"""Regression tests for architecture-specific release image selection."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


RELEASE = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release.yml"
IMAGE = "localhost:5000/qwixx-ai"
INDEX = "sha256:" + "f" * 64
AMD = "sha256:" + "a" * 64
ARM = "sha256:" + "b" * 64
FAKE_DOCKER = '''#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
with open(os.environ["FAKE_DOCKER_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")
if args[:4] == ["buildx", "imagetools", "inspect", "--raw"]:
    print(os.environ["FAKE_MANIFEST"])
elif args[:1] in (["pull"], ["tag"], ["run"]):
    pass
elif args[:2] == ["image", "inspect"]:
    if os.environ.get("FAKE_BAD_ARM") == "1" and args[-1] == "qwixx-ai:release-arm64":
        print("amd64")
    else:
        print(args[-1].rsplit("-", 1)[-1])
else:
    sys.exit("Unexpected Docker command: " + repr(args))
'''


def _load_script():
    text = RELEASE.read_text(encoding="utf-8")
    section = text.split("      - name: Load exact architecture images for testing\n", 1)[1]
    section = section.split("      - name: Scan exact AMD64 release image\n", 1)[0]
    body = section.split("        run: |\n", 1)[1]
    return "\n".join(line[10:] for line in body.splitlines() if line.startswith("          "))


def _entry(arch, digest):
    return {"platform": {"os": "linux", "architecture": arch}, "digest": digest}


def _execute(tmp_path, entries, *, bad_arm=False):
    assert shutil.which("jq"), "Release manifest validation requires jq"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text(FAKE_DOCKER, encoding="utf-8")
    docker.chmod(0o755)
    log = tmp_path / "docker-commands.jsonl"
    env = {
        **os.environ,
        "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"],
        "DIGEST": INDEX,
        "FAKE_MANIFEST": json.dumps({"schemaVersion": 2, "manifests": entries}),
        "FAKE_DOCKER_LOG": str(log),
        "FAKE_BAD_ARM": "1" if bad_arm else "0",
    }
    completed = subprocess.run(
        ["bash", "-c", _load_script()],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    commands = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return completed, commands


def test_release_tags_use_distinct_platform_manifests(tmp_path):
    entries = [_entry("amd64", AMD), _entry("arm64", ARM), _entry("unknown", "sha256:" + "c" * 64)]
    completed, commands = _execute(tmp_path, entries)
    assert completed.returncode == 0, completed.stderr
    assert commands[0] == ["buildx", "imagetools", "inspect", "--raw", IMAGE + "@" + INDEX]
    pulls = [command for command in commands if command[0] == "pull"]
    assert pulls == [
        ["pull", "--platform", "linux/amd64", IMAGE + "@" + AMD],
        ["pull", "--platform", "linux/arm64", IMAGE + "@" + ARM],
    ]
    tags = [command for command in commands if command[0] == "tag"]
    assert tags == [
        ["tag", IMAGE + "@" + AMD, "qwixx-ai:release-amd64"],
        ["tag", IMAGE + "@" + ARM, "qwixx-ai:release-arm64"],
    ]
    assert len([command for command in commands if command[0] == "run"]) == 2


@pytest.mark.parametrize(
    "entries",
    [
        [_entry("amd64", AMD)],
        [_entry("amd64", AMD), _entry("amd64", AMD), _entry("arm64", ARM)],
        [_entry("amd64", "sha256:invalid"), _entry("arm64", ARM)],
        [_entry("amd64", AMD), _entry("arm64", "sha256:invalid")],
    ],
)
def test_missing_duplicate_or_invalid_platform_digests_fail_closed(tmp_path, entries):
    completed, commands = _execute(tmp_path, entries)
    assert completed.returncode != 0
    assert "Expected one valid linux/" in completed.stderr
    assert not any(command[0] == "run" and "qwixx-ai:release-arm64" in command for command in commands)


def test_local_architecture_mismatch_aborts_before_arm_smoke_test(tmp_path):
    completed, commands = _execute(
        tmp_path, [_entry("amd64", AMD), _entry("arm64", ARM)], bad_arm=True
    )
    assert completed.returncode != 0
    assert len([command for command in commands if command[0] == "run"]) == 1


def test_arm_scan_is_not_forced_after_failed_image_loading():
    text = RELEASE.read_text(encoding="utf-8")
    arm = text.split("      - name: Scan exact ARM64 release image\n", 1)[1]
    arm = arm.split("      - uses: actions/upload-artifact@", 1)[0]
    assert "\n        if:" not in arm
    assert "exit-code: '1'" in arm
    assert "ignore-unfixed: 'false'" in arm
    assert "image-ref: qwixx-ai:release-arm64" in arm
