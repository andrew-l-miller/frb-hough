"""Calculate and record a PEP 440 version for the trusted publishing workflow."""
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

from packaging.version import Version

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 test matrix
    import tomli as tomllib


NAME = "frb-hough"
VERSION_RE = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:a([1-9]\d*))?")


def next_version(current: str, bump: str) -> str:
    match = VERSION_RE.fullmatch(current)
    if match is None:
        raise ValueError(f"Expected X.Y.Z or X.Y.ZaN, got {current!r}")
    major, minor, patch = map(int, match.groups()[:3])
    alpha = match.group(4)
    base = f"{major}.{minor}.{patch}"
    if bump == "initial":
        if alpha is not None:
            raise ValueError("Initial requires an unreleased X.Y.Z version.")
        return base + "a1"
    if bump == "alpha":
        if alpha is None:
            raise ValueError("Alpha requires an existing alpha; otherwise use initial or a stable bump.")
        return base + f"a{int(alpha) + 1}"
    if bump == "final":
        if alpha is None:
            raise ValueError("Final requires an existing alpha version.")
        return base
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "major":
        return f"{major + 1}.0.0"
    raise ValueError(f"Unknown bump: {bump}")


def pypi_releases() -> set[str] | None:
    """Return published versions, or None for an HTTP 404 (first release)."""
    request = urllib.request.Request(
        f"https://pypi.org/pypi/{NAME}/json",
        headers={"User-Agent": "frb-hough-release-workflow"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            releases = json.load(response)["releases"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    if not isinstance(releases, dict):
        raise ValueError("Unexpected PyPI release response")
    return set(releases)


def validate_release(version: str, bump: str, releases: set[str] | None) -> None:
    if releases is None:
        if bump != "initial":
            raise ValueError("Project not found on PyPI. Use initial for the first release.")
        return
    if bump == "initial":
        raise ValueError("Project already exists on PyPI; initial is only for the first release.")
    existing = [Version(release) for release in releases]
    if existing and Version(version) <= max(existing):
        raise ValueError(f"Version {version} is not newer than existing PyPI releases. Sync metadata first.")


def prepare(path: Path, bump: str) -> str:
    original = path.read_text(encoding="utf-8")
    project = tomllib.loads(original)["project"]
    if project["name"] != NAME:
        raise ValueError("Unexpected project name")
    current = project["version"]
    version = next_version(current, bump)
    validate_release(version, bump, pypi_releases())
    updated, count = re.subn(
        r'(?m)^version[ \t]*=[ \t]*"' + re.escape(current) + r'"[ \t]*$',
        f'version = "{version}"',
        original,
    )
    if count != 1 or tomllib.loads(updated)["project"]["version"] != version:
        raise ValueError("Could not update exactly one project version")
    path.write_text(updated, encoding="utf-8")
    print(f"Release version: {current} -> {version}")
    return version


if __name__ == "__main__":
    version = prepare(Path("pyproject.toml"), os.environ["BUMP"])
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"version={version}", file=output)
