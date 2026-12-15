"""External Ignition CLI entrypoint exposing the 84GB RTX 6000D DeepSeek V4.1 recipe."""

from __future__ import annotations

from pathlib import Path

from .recipe import recipes
from .recipe_tp8 import tp8_recipes


def main(argv=None) -> int:
    from ignition.cli import main as ignition_main
    import hyperflare_recipes

    pkg_root = Path(__file__).resolve().parent
    upstream_root = Path(hyperflare_recipes.__file__).resolve().parent
    return ignition_main(
        argv,
        recipes=recipes(),
        prog="ignition-86kd",
        source_roots=(
            ("hyperflare_86kd", pkg_root),
            ("hyperflare_recipes", upstream_root),
        ),
    )


def main_tp8(argv=None) -> int:
    from ignition.cli import main as ignition_main
    import hyperflare_recipes

    pkg_root = Path(__file__).resolve().parent
    upstream_root = Path(hyperflare_recipes.__file__).resolve().parent
    return ignition_main(
        argv,
        recipes=tp8_recipes(),
        prog="ignition-ds41-tp8",
        source_roots=(
            ("hyperflare_86kd", pkg_root),
            ("hyperflare_recipes", upstream_root),
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
