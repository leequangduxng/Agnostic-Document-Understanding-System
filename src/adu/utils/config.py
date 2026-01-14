"""
Config utilities.

Provides:
- load_config(path) -> DictNamespace: YAML -> nested attribute-accessible object.
"""

from typing import Any, Dict
from argparse import Namespace
import yaml
import os


class DictNamespace:
    """
    Simple wrapper to access dict with attribute access recursively.
    Example:
      cfg = DictNamespace({"a": {"b": 1}})
      cfg.a.b -> 1
    """

    def __init__(self, d: Dict[str, Any]):
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, DictNamespace(v))
            else:
                setattr(self, k, v)

    def to_dict(self) -> Dict[str, Any]:
        def rec(x):
            if isinstance(x, DictNamespace):
                return {k: rec(v) for k, v in x.__dict__.items()}
            return x

        return rec(self)

    def __repr__(self):
        return f"DictNamespace({self.to_dict()})"


def load_config(path: str) -> DictNamespace:
    """
    Load YAML configuration file and return a DictNamespace.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        cfg = {}

    return DictNamespace(cfg)
