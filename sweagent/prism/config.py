"""Project-level orchestration settings, persisted at ``.prism/project.json``.

Everything that is not a SWE-agent setting (SWE-agent settings stay in the
YAML files passed with ``--swe-config``) lives here.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_CONFIG_REL = ".prism/project.json"


class ConfigError(ValueError):
    """Malformed project-level orchestration config."""


def default_test_cmd() -> list[str]:
    # Use the interpreter running the harness so the venv is always right.
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]


@dataclass
class ProjectConfig:
    test_cmd: list[str] = field(default_factory=default_test_cmd)
    test_paths: list[str] = field(default_factory=lambda: ["tests/**"])
    heldout_dir: str = ".prism/heldout"
    heldout_target: str = "tests/_heldout"
    test_timeout: int = 300
    layer: str = "orchestrate"
    rounds: int = 2
    worker_model: str = ""
    escalate_model: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: object) -> "ProjectConfig":
        if not isinstance(data, dict):
            raise ConfigError(f"{PROJECT_CONFIG_REL} must contain a JSON object")
        base = cls()
        known = set(base.to_dict())
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigError(f"unknown key(s) in {PROJECT_CONFIG_REL}: {', '.join(unknown)}")
        values = {**base.to_dict(), **data}
        for key in ("test_cmd", "test_paths"):
            raw = values[key]
            if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
                raise ConfigError(f"{key} must be a list of strings")
        for key in ("heldout_dir", "heldout_target", "layer", "worker_model", "escalate_model"):
            if not isinstance(values[key], str):
                raise ConfigError(f"{key} must be a string")
        if values["layer"] not in ("orchestrate", "single"):
            raise ConfigError("layer must be 'orchestrate' or 'single'")
        for key in ("test_timeout", "rounds"):
            if not isinstance(values[key], int) or isinstance(values[key], bool):
                raise ConfigError(f"{key} must be an integer")
        if values["rounds"] < 1:
            raise ConfigError("rounds must be >= 1")
        return cls(**values)


def project_config_path(workspace: Path) -> Path:
    return Path(workspace) / PROJECT_CONFIG_REL


def load_project_config(workspace: Path) -> ProjectConfig:
    path = project_config_path(workspace)
    if not path.exists():
        return ProjectConfig()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"malformed {PROJECT_CONFIG_REL}: {exc}") from exc
    return ProjectConfig.from_dict(data)


def save_project_config(workspace: Path, config: ProjectConfig) -> Path:
    path = project_config_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return path
