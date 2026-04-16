"""
Utilities for loading nested dataclass configs from YAML.
"""
from __future__ import annotations

from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml


T = TypeVar("T")


def merge_dataclass(instance: T, overrides: dict[str, Any]) -> T:
    """Recursively merges a dict of overrides into a dataclass instance."""
    if not is_dataclass(instance):
        raise TypeError("merge_dataclass expects a dataclass instance")

    values: dict[str, Any] = {}
    for field_def in fields(instance):
        current_value = getattr(instance, field_def.name)
        if field_def.name not in overrides:
            values[field_def.name] = current_value
            continue

        override_value = overrides[field_def.name]
        if is_dataclass(current_value) and isinstance(override_value, dict):
            values[field_def.name] = merge_dataclass(current_value, override_value)
        else:
            values[field_def.name] = override_value

    return type(instance)(**values)


def load_yaml_into_dataclass(path: str | Path, instance: T) -> T:
    """Loads YAML config and merges it into a default dataclass instance."""
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at top level of {config_path}")
    return merge_dataclass(instance, raw)


def dataclass_to_dict(instance: Any) -> dict[str, Any]:
    """Converts a dataclass tree to a plain dict."""
    if not is_dataclass(instance):
        raise TypeError("dataclass_to_dict expects a dataclass instance")
    return asdict(instance)
