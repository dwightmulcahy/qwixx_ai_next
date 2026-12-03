from pathlib import Path

RELEASE = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release.yml"


def test_published_image_carries_oci_version_labels():
    """Version metadata must be on the exact scanned image that gets published."""
    text = RELEASE.read_text(encoding="utf-8")
    candidate_step = "Build exact multi-platform release candidate"
    publish_step = "Publish scanned manifest and attestations without rebuilding"
    assert candidate_step in text
    assert publish_step in text
    candidate = text.split(candidate_step, 1)[1].split(publish_step, 1)[0]
    for label in (
        "org.opencontainers.image.version=",
        "org.opencontainers.image.revision=",
        "org.opencontainers.image.created=",
        "org.opencontainers.image.source=",
    ):
        assert label in candidate, label
    assert text.index("Scan exact AMD64 release image") < text.index(publish_step)
    assert text.index("Scan exact ARM64 release image") < text.index(publish_step)
    assert text.index("Smoke test both exact release images") < text.index(publish_step)
