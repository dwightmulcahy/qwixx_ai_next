import json
import os
from pathlib import Path
import subprocess

import pytest

workflow = Path(".github/workflows/release.yml").read_text()
checks = workflow.split("Require successful CI for tagged commit")[1].split("Bundle release notes")[0]
run_filter, jobs_filter = [part.split("'")[0] for part in checks.split("""--arg sha "$SHA" '""")[1:]]


def accepts(expression, data):
    result = subprocess.run(["jq", "-e", "--arg", "sha", "abc", expression],
                            input=json.dumps(data), text=True, capture_output=True)
    assert result.returncode in (0, 1, 4), result.stderr
    return result.returncode == 0


@pytest.mark.parametrize("change", [{"status": "queued"}, {"conclusion": "cancelled"},
                                    {"conclusion": "failure"}, {"head_sha": "other"},
                                    {"path": "other"}, {"event": "pull_request"}, {"head_branch": "other"}])
def test_latest_run_only(change):
    run = dict(id=12, path=".github/workflows/tests.yml", head_sha="abc", event="push",
               head_branch="main", status="completed", conclusion="success")
    assert accepts(run_filter, {"workflow_runs": [run]})
    assert not accepts(run_filter, {"workflow_runs": [run | change, run]})
    assert not accepts(run_filter, {"workflow_runs": []})


def test_gate_alone_is_insufficient():
    names = ["Training and recovery", "Browser and HTTP integration", "Full regression suite",
             "Validate Compose configurations", "Docker API integration (amd64)",
             "Docker API integration (arm64)", "Chromium browser smoke",
             "Python dependency vulnerability audit", "Shared Python lint / lint", "CI gate"]
    jobs = [dict(name=name, head_sha="abc", conclusion="success") for name in names]
    assert accepts(jobs_filter, dict(jobs=jobs, total_count=len(jobs)))
    assert not accepts(jobs_filter, dict(jobs=jobs[-1:], total_count=1))
    jobs[0]["conclusion"] = "skipped"
    assert not accepts(jobs_filter, dict(jobs=jobs, total_count=len(jobs)))


def test_release_checks_before_tagged_code():
    assert 'git rev-parse "refs/tags/$VERSION^{commit}"' in workflow
    assert workflow.index('test "$SHA" = "$GITHUB_SHA"') < workflow.index("python3 scripts/build_changelog")
    assert 'test "$SHA" = "$(git rev-parse HEAD)"' in workflow
    assert "check-runs" not in workflow

def test_release_does_not_persist_checkout_credentials():
    checkout = workflow.split("uses: actions/checkout@", 1)[1].split("- name:", 1)[0]
    assert "persist-credentials: false" in checkout


@pytest.mark.parametrize("copy_exit", [0, 31])
def test_publish_uses_isolated_registry_credentials(tmp_path, copy_exit):
    publish = workflow.split("Publish scanned manifest and attestations without rebuilding", 1)[1]
    publish = publish.split("Create or update GitHub Release", 1)[0]
    body = publish.split("        run: |\n", 1)[1]
    script = "\n".join(line[10:] for line in body.splitlines() if line.startswith("          "))
    fake = tmp_path / "skopeo"
    fake.write_text("""#!/bin/bash
set -euo pipefail
command=$1
[[ "$2" == --authfile ]]
if [[ "$command" == login ]]; then
    [[ "$(< /dev/stdin)" == fake-token ]]
    printf '%s' fake-credentials > "$3"
    printf '%s' "$3" > "$AUTHFILE_PATH"
else
    [[ "$command" == copy && "$4" == --all && "$5" == --preserve-digests ]]
    [[ -z "${TOKEN:-}" && "$3" == "$(< "$AUTHFILE_PATH")" && -f "$3" ]]
    [[ "${7}" == "docker://localhost:5000/qwixx-ai@$DIGEST" ]]
    [[ "${8}" == "docker://docker.io/$USERNAME/qwixx-ai:1.2.3" ]]
    exit "$COPY_EXIT"
fi
""")
    fake.chmod(0o700)
    log = tmp_path / "authfile-path"
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=10,
        env={**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
             "TMPDIR": str(tmp_path), "AUTHFILE_PATH": str(log), "COPY_EXIT": str(copy_exit),
             "USERNAME": "test-user", "TOKEN": "fake-token", "DIGEST": "sha256:" + "a" * 64,
             "VERSION": "v1.2.3", "PUBLISH_MAJOR": "false", "PUBLISH_MINOR": "false",
             "PUBLISH_LATEST": "false"},
    )
    assert result.returncode == copy_exit, result.stderr
    assert not Path(log.read_text()).parent.exists()
    assert "fake-token" not in result.stdout + result.stderr
