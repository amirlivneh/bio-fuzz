"""Load ``projects/<name>/project.yaml``."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .search import KNOWN


@dataclass
class KnownIssue:
    """A finding that is tracked elsewhere (e.g. a bug in a dependency) and is not filed here.

    ``match`` is a regular expression searched in the finding signature. ``targets`` limits it to
    some targets. Matching findings are still recorded in the report, as "suppressed".
    """

    match: str
    reason: str
    link: str = ""
    targets: list[str] = field(default_factory=list)

    def matches(self, target: str, signature: str) -> bool:
        if self.targets and target not in self.targets:
            return False
        return re.search(self.match, signature) is not None


@dataclass
class KnownWhenWritten:
    """A bug that the author of a test already knew when they wrote the test. Its issue says so.

    ``how`` is a key of :data:`biofuzz.search.KNOWN`: ``read`` (seen in the project's code), ``local run``
    (seen in a local run while the test was written) or ``reported`` (somebody had reported it).
    ``match`` and ``targets`` work as in :class:`KnownIssue`.
    """

    match: str
    how: str
    targets: list[str] = field(default_factory=list)

    matches = KnownIssue.matches

    def __post_init__(self) -> None:
        if self.how not in KNOWN:
            raise ValueError(f"known_when_written: how is {self.how!r}, expected one of {', '.join(KNOWN)}")


@dataclass
class Project:
    name: str
    path: Path
    display_name: str = ""
    repo: str = ""
    branch: str = "main"
    description: str = ""
    packages: list[str] = field(default_factory=list)
    install: list[str] = field(default_factory=list)
    python: str = "3.12"
    target_options: dict[str, dict] = field(default_factory=dict)
    known_issues: list[KnownIssue] = field(default_factory=list)
    known_when_written: list[KnownWhenWritten] = field(default_factory=list)
    renamed_parameters: dict[str, str] = field(default_factory=dict)  # new name: old name (for ``biofuzz bisect``)
    build_native: str = ""  # builds extension modules in place, in a checkout (for ``biofuzz bisect``)
    native_sources: list[str] = field(default_factory=list)  # paths outside of the packages that ``build_native`` compiles
    coverage_build: str = ""  # builds the same release with programs that record their lines, into a folder (biofuzz/programs.py)
    release_command: str = ""  # prints the version of a project that is tested as released programs, not as a Python package

    @property
    def harness_dir(self) -> Path:
        return self.path / "harnesses"

    @property
    def targets(self) -> list[str]:
        return sorted(p.stem.removeprefix("fuzz_") for p in self.harness_dir.glob("fuzz_*.py"))

    def harness(self, target: str) -> Path:
        return self.harness_dir / f"fuzz_{target}.py"

    def seeds(self, target: str) -> Path:
        return self.path / "seeds" / target

    def dictionary(self, target: str) -> Path | None:
        """A libFuzzer dictionary for the target: ``dicts/<target>.dict``, or the file named by the
        target's ``dict`` option in project.yaml (``dict: smiles`` is ``dicts/smiles.dict``)."""
        for name in (f"{target}.dict", f"{self.option(target, 'dict', '')}.dict"):
            p = self.path / "dicts" / name
            if name != ".dict" and p.exists():
                return p
        return None

    def option(self, target: str, key: str, default):
        return (self.target_options.get(target) or {}).get(key, default)

    def suppressed(self, target: str, signature: str) -> KnownIssue | None:
        for k in self.known_issues:
            if k.matches(target, signature):
                return k
        return None

    def known(self, target: str, signature: str) -> str:
        """How the author of the test knew of this bug, "" when nobody recorded that they did."""
        return next((k.how for k in self.known_when_written if k.matches(target, signature)), "")

    def meta(self, commit: str = "") -> dict:
        return {
            "name": self.name,
            "display_name": self.display_name or self.name,
            "repo": self.repo,
            "branch": self.branch,
            "packages": self.packages,
            "python": self.python,
            "targets": self.targets,
            "coverage_build": self.coverage_build.replace("{commit}", commit or self.branch),
            "install": [c.replace("{commit}", commit or self.branch) for c in self.install],
        }


def load_project(path: str | Path) -> Project:
    path = Path(path).resolve()
    meta = yaml.safe_load((path / "project.yaml").read_text()) or {}
    return Project(
        name=meta.get("name", path.name),
        path=path,
        display_name=meta.get("display_name", ""),
        repo=meta.get("repo", ""),
        branch=meta.get("branch", "main"),
        description=meta.get("description", ""),
        packages=list(meta.get("packages") or [path.name]),
        install=list(meta.get("install") or []),
        python=str(meta.get("python") or "3.12"),
        target_options=dict(meta.get("targets") or {}),
        known_issues=[KnownIssue(**k) for k in meta.get("known_issues") or []],
        known_when_written=[KnownWhenWritten(**k) for k in meta.get("known_when_written") or []],
        renamed_parameters=dict(meta.get("renamed_parameters") or {}),
        build_native=meta.get("build_native", ""),
        native_sources=list(meta.get("native_sources") or []),
        coverage_build=meta.get("coverage_build", ""),
        release_command=meta.get("release_command", ""),
    )


def all_projects(root: str | Path = "projects") -> list[Project]:
    return [load_project(p.parent) for p in sorted(Path(root).glob("*/project.yaml"))]
