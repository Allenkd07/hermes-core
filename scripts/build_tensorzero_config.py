"""
Write the TensorZero gateway config for a set of domains.

    python scripts/build_tensorzero_config.py                     # domains from HERMES_DOMAINS (default: example)
    python scripts/build_tensorzero_config.py --domains a,b -o tensorzero.generated.toml

Then point the gateway at it, e.g. `TENSORZERO_CONFIG=./tensorzero.generated.toml docker compose up`.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `src`


def main() -> int:
    from src.core.domain import DEFAULT_DOMAINS, parse_domain_names
    from src.core.paths import REPO_ROOT
    from src.core.tensorzero_config import build_gateway_config

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domains", default=os.getenv("HERMES_DOMAINS", DEFAULT_DOMAINS))
    parser.add_argument("-o", "--output", default=str(REPO_ROOT / "tensorzero.generated.toml"))
    args = parser.parse_args()

    names = parse_domain_names(args.domains)
    Path(args.output).write_text(build_gateway_config(names), encoding="utf-8")
    print(f"Wrote {args.output} for domains: {', '.join(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
