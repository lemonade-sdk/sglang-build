"""Cheap named access to the arguments of a hooked call.

``inspect.Signature.bind`` costs several microseconds; prefill calls the MoE and dense
hooks once per layer outside CUDA graphs, so the lookup is precomputed per target.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable


class ArgView:
    def __init__(self, fn: Callable):
        params = list(inspect.signature(inspect.unwrap(fn)).parameters.values())
        self._index = {p.name: i for i, p in enumerate(params)}
        self._default = {
            p.name: p.default for p in params if p.default is not inspect.Parameter.empty
        }

    def __call__(self, args: tuple, kwargs: dict, name: str) -> Any:
        if name in kwargs:
            return kwargs[name]
        i = self._index[name]
        if i < len(args):
            return args[i]
        return self._default[name]

    def given(self, args: tuple, kwargs: dict, name: str) -> bool:
        return name in kwargs or self._index[name] < len(args)
