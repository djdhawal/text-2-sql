"""Dataset loaders. Each loader returns a list of ``t2s.formats.ExampleRow``.

``LOADERS`` maps a dataset name (one of ``t2s.formats.SOURCES``) to its loader.
All loaders share one signature::

    load_x(root, split="dev", limit=None, sample_values=False, data_root=None, meta=None, ...)

Only ``load_spider`` is imported eagerly. The other modules are imported the first
time their loader is called, so a missing or broken module only affects that dataset.
"""

from __future__ import annotations

from importlib import import_module
from typing import Callable, Dict, List

from t2s.formats import ExampleRow
from t2s.loaders.spider import load_spider

Loader = Callable[..., List[ExampleRow]]


def _lazy(module: str, name: str) -> Loader:
    """Return a wrapper that imports ``module.name`` on first call and forwards to it."""

    def loader(*args, **kwargs) -> List[ExampleRow]:
        return getattr(import_module(module), name)(*args, **kwargs)

    loader.__name__ = loader.__qualname__ = name
    loader.__doc__ = f"Lazy wrapper for {module}.{name}."
    return loader


LOADERS: Dict[str, Loader] = {
    "spider": load_spider,
    "bird": _lazy("t2s.loaders.bird", "load_bird"),
    "spider_syn": _lazy("t2s.loaders.spider_variants", "load_spider_syn"),
    "spider_realistic": _lazy("t2s.loaders.spider_variants", "load_spider_realistic"),
    "spider_dk": _lazy("t2s.loaders.spider_variants", "load_spider_dk"),
}


def get_loader(name: str) -> Loader:
    """Return the loader for dataset ``name``; raise ValueError for unknown names."""
    try:
        return LOADERS[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; expected one of {sorted(LOADERS)}") from None


__all__ = ["LOADERS", "Loader", "get_loader", "load_spider"]
