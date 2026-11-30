"""Dataset loaders. Each loader returns a list of ``t2s.formats.ExampleRow``."""

from t2s.loaders.spider import load_spider

__all__ = ["load_spider"]
