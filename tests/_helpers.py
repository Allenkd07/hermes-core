"""Small shared helpers for tests (tests/ is on sys.path under pytest's default import mode)."""

from pathlib import Path


def load_toml(path: Path) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10 (the dev extra installs tomli)
        import tomli as tomllib
    return tomllib.loads(path.read_text(encoding="utf-8"))
