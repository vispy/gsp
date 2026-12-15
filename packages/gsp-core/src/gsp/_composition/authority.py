"""Static dispatch checks for the optional, versioned capture profile."""

from __future__ import annotations

import inspect
from types import CodeType, BuiltinFunctionType, FunctionType, ModuleType

from .evidence import require


def _defaults(fn: FunctionType) -> tuple[tuple[str, int], ...]:
    return tuple((k, id(v)) for k, v in (fn.__kwdefaults__ or {}).items())


class Dispatch:
    """Snapshot methods before user data, including helper references and defaults."""

    def __init__(self, *owners: ModuleType | type[object]) -> None:
        self.items: list[tuple[ModuleType | type[object], str, object]] = []
        self.types: list[tuple[type[object], frozenset[str]]] = []
        self.methods: list[
            tuple[
                FunctionType,
                CodeType,
                tuple[object, ...] | None,
                tuple[tuple[str, int], ...],
                tuple[int, ...],
            ]
        ] = []
        for owner in owners:
            self._bind(owner)

    def _bind(self, owner: ModuleType | type[object]) -> None:
        if isinstance(owner, type):
            self.types.append((owner, frozenset(vars(owner))))
        for k, obj in vars(owner).items():
            if k.startswith("__") and not isinstance(owner, type):
                continue
            if type(obj) not in (
                FunctionType,
                BuiltinFunctionType,
                ModuleType,
                type,
                property,
                classmethod,
                staticmethod,
            ):
                continue
            self.items.append((owner, k, obj))
            if type(obj) is type and getattr(owner, "__name__", None) == obj.__module__:
                self._bind(obj)
            if type(obj) is property:
                obj = obj.fget
            if type(obj) in (classmethod, staticmethod):
                obj = obj.__func__
            if type(obj) is FunctionType:
                self.methods.append(
                    (
                        obj,
                        obj.__code__,
                        obj.__defaults__,
                        _defaults(obj),
                        tuple(id(c.cell_contents) for c in obj.__closure__ or ()),
                    )
                )

    def verify(self) -> None:
        for cls, names in self.types:
            require(frozenset(vars(cls)) == names, "changed class dispatch")
        for owner, key, original in self.items:
            require(inspect.getattr_static(owner, key) is original, "changed operation " + key)
        for fn, code, defaults, named, cells in self.methods:
            require(
                fn.__code__ is code
                and fn.__defaults__ is defaults
                and _defaults(fn) == named
                and tuple(id(c.cell_contents) for c in fn.__closure__ or ()) == cells,
                "changed callable " + fn.__qualname__,
            )
