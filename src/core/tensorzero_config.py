"""
TensorZero gateway config assembled from the root file and the domain packs.

The root `tensorzero.toml` defines the gateway and the models; each pack adds
its own functions in `src/domains/<name>/tensorzero.toml` (by convention named
`<domain>_<role>`). The gateway reads a single file, so `build_gateway_config()`
validates the fragments and concatenates the root with the chosen ones.

A fragment may only define `[functions.*]` tables, and no two fragments may
touch the same function. That keeps concatenation safe: a pack cannot add bare
keys to the root's last table, change a shared model, or slip a variant into
another pack's function.
"""

from pathlib import Path
from typing import Iterable

from src.core.paths import REPO_ROOT

ROOT_CONFIG = REPO_ROOT / "tensorzero.toml"
DOMAINS_DIR = REPO_ROOT / "src" / "domains"


def _loads(text: str) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    return tomllib.loads(text)


def domain_fragment(name: str) -> Path:
    return DOMAINS_DIR / name / "tensorzero.toml"


def _known_domains() -> set[str]:
    return {p.name for p in DOMAINS_DIR.iterdir() if p.is_dir() and (p / "__init__.py").exists()}


def _fragment(name: str) -> tuple[str, set[str]]:
    """(text, function names) of a pack's fragment, after validating its shape."""
    path = domain_fragment(name)
    text = path.read_text(encoding="utf-8")
    parsed = _loads(text)
    extra = set(parsed) - {"functions"}
    if extra:
        raise ValueError(f"{path}: only [functions.*] tables are allowed, found {sorted(extra)}")
    return text, set(parsed.get("functions", {}))


def build_gateway_config(domain_names: Iterable[str], root: Path = ROOT_CONFIG) -> str:
    """Root config + each named domain's fragment. Unknown domains are an error;
    a known domain without a fragment simply adds no functions."""
    known = _known_domains()
    root_text = root.read_text(encoding="utf-8")
    owners = {fn: "the root tensorzero.toml" for fn in _loads(root_text).get("functions", {})}
    parts = [root_text.rstrip() + "\n"]
    for name in domain_names:
        if name not in known:
            raise ValueError(f"Unknown domain '{name}'. Available: {sorted(known)}")
        if not domain_fragment(name).exists():
            continue
        text, functions = _fragment(name)
        clashes = sorted(fn for fn in functions if fn in owners)
        if clashes:
            raise ValueError(f"{name}: functions already defined by {owners[clashes[0]]}: {clashes}")
        owners.update({fn: f"the {name} pack" for fn in functions})
        parts.append(f"\n# ── from the {name} domain pack " + "─" * 40 + "\n\n" + text.strip() + "\n")
    config = "".join(parts)
    _loads(config)  # final sanity check
    return config


def fragment_domains() -> list[str]:
    """Domains that ship a TensorZero fragment."""
    return sorted(p.parent.name for p in DOMAINS_DIR.glob("*/tensorzero.toml"))


def load_all_functions(root: Path = ROOT_CONFIG) -> tuple[dict, dict]:
    """(functions, models) from the root file plus EVERY domain fragment present."""
    config = _loads(build_gateway_config(fragment_domains(), root))
    return config.get("functions", {}), config.get("models", {})
