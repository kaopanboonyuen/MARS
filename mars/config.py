# ------------------------------------------------------------------------------
# MARS-CarDD: reference implementation of
#   "MARS: Mask Attention Refinement with Sequential Quadtree Nodes"
#
# If you use this code, please cite:
#
#   @inproceedings{panboonyuen2023mars,
#     title     = {MARS: Mask Attention Refinement with Sequential Quadtree Nodes},
#     author    = {Panboonyuen, Teerapong},
#     booktitle = {ICIAP},
#     address   = {Università degli Studi di Udine, Italy},
#     pages     = {28--38},
#     year      = {2023},
#     publisher = {Springer Nature Switzerland}
#   }
#
# Project page: https://kaopanboonyuen.github.io/MARS/
# ------------------------------------------------------------------------------
"""Tiny YAML config system: multiple files are deep-merged, then `a.b.c=value` overrides."""
import copy
from typing import Any, Dict, Iterable, List

import yaml


class Cfg(dict):
    """dict with attribute access (raises AttributeError on missing keys)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def _to_cfg(x: Any) -> Any:
    if isinstance(x, dict):
        return Cfg({k: _to_cfg(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_to_cfg(v) for v in x]
    return x


def cfg_to_dict(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: cfg_to_dict(v) for k, v in x.items()}
    if isinstance(x, list):
        return [cfg_to_dict(v) for v in x]
    return x


def _deep_update(a: Dict, b: Dict) -> Dict:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _deep_update(a[k], v)
        else:
            a[k] = copy.deepcopy(v)
    return a


def load_config(paths: Iterable[str], opts: List[str] = ()) -> Cfg:
    merged: Dict = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            _deep_update(merged, yaml.safe_load(f) or {})
    for o in opts or []:
        if "=" not in o:
            raise ValueError(f"override must look like a.b=value, got '{o}'")
        key, val = o.split("=", 1)
        node = merged
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return _to_cfg(merged)
