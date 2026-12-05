"""Example domain pack: the smallest complete domain, as a template for new ones.

See docs/adding-a-domain.md. Run it alone with HERMES_DOMAINS=example.
"""


def build_domain():
    from src.domains.example.domain import build_domain as _build

    return _build()
