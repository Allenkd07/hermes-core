"""
(Re)build a domain's tool embeddings file + meta file.

Embeds tools that are missing or whose description changed; with --all, or when
EMBEDDING_MODEL differs from the model recorded in the meta file, re-embeds
everything so vectors from two models are never mixed. Commit both files.

    python scripts/refresh_tool_embeddings.py --domain travel                   # missing/stale only
    python scripts/refresh_tool_embeddings.py --domain travel --all             # rebuild every vector
    python scripts/refresh_tool_embeddings.py --domain travel --trust-existing  # first run on a pre-meta file
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `src`


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", required=True, help="domain pack whose tool registry to embed")
    parser.add_argument("--all", action="store_true", help="re-embed every tool")
    parser.add_argument("--trust-existing", action="store_true",
                        help="existing vectors without a meta file were made with EMBEDDING_MODEL")
    args = parser.parse_args()

    from src.core.domain import load_domain
    from src.core.tools.catalog import load_catalog
    from src.core.tools.embedding_index import Embedder, build_embeddings

    spec = load_domain(args.domain).tools
    if spec is None:
        print(f"Domain '{args.domain}' has no tool selection.")
        return 1
    tools = load_catalog(spec.registry_path, spec.excluded)
    if not tools:
        print(f"No tools in {spec.registry_path}")
        return 1
    summary = build_embeddings(tools, spec.embeddings_path, Embedder(),
                               rebuild_all=args.all, trust_existing=args.trust_existing)
    print(f"{spec.embeddings_path.name}: embedded {summary['embedded']}, "
          f"total {summary['total']}, failed {summary['failed'] or 'none'}")
    return 0 if not summary["failed"] else 2


if __name__ == "__main__":
    sys.exit(main())
