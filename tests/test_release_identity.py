import json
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
