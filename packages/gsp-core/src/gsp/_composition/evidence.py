"""Private typed evidence for the detached figure program experiment."""

from collections.abc import Buffer
from typing import TypedDict
from numpy.typing import NDArray
import hashlib
import math
import struct
from dataclasses import fields, is_dataclass
from enum import Enum


import numpy as np

REGULAR_SHA = "3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22"


class ArrayRecord(TypedDict):
    shape: list[int]
    dtype: str
    nbytes: int
    sha256: str


def require(condition: object, reason: str) -> None:
    if not condition:
        raise ValueError("private figure composition: " + reason)


def sha(data: Buffer) -> str:
    return hashlib.sha256(data).hexdigest()


def array_record(data: NDArray[np.generic]) -> ArrayRecord:
    require(
        type(data) is np.ndarray and data.dtype.kind in "biuf" and not data.dtype.metadata,
        "plain real array required",
    )
    return ArrayRecord(
        shape=list(data.shape),
        dtype=data.dtype.str,
        nbytes=data.nbytes,
        sha256=sha(np.ascontiguousarray(data).tobytes()),
    )


def digest(data: object) -> str:
    """Hash exact typed fields, including immutable snapshots' canonical array storage."""
    h = hashlib.sha256()

    def feed(kind: bytes, blob: bytes | memoryview = b"") -> None:
        h.update(kind)
        h.update(struct.pack(">Q", len(blob)))
        h.update(blob)

    def item(v: object) -> None:
        t = type(v)
        if v is None:
            feed(b"n")
        elif type(v) is bool:
            feed(b"b", bytes([v]))
        elif type(v) is str:
            feed(b"s", v.encode("utf8"))
        elif type(v) is bytes:
            feed(b"y", v)
        elif type(v) is int:
            feed(b"i", str(v).encode("ascii"))
        elif type(v) is float:
            require(math.isfinite(v), "nonfinite evidence")
            feed(b"f", struct.pack(">d", v))
        elif type(v) is np.ndarray:
            feed(b"a")
            item(v.dtype.str)
            item(tuple(v.shape))
            require(
                v.flags.c_contiguous and not v.dtype.hasobject,
                "invalid normalized image",
            )
            feed(b"r", memoryview(v).cast("B"))
        elif type(v) is tuple or type(v) is list:
            feed(b"t" if t is tuple else b"left", struct.pack(">Q", len(v)))
            for x in v:
                item(x)
        elif type(v) is dict:
            require(all(type(k) is str for k in v), "nonstring evidence key")
            feed(b"d", struct.pack(">Q", len(v)))
            for key in sorted(v):
                item(key)
                item(v[key])
        elif isinstance(v, Enum):
            feed(b"e", t.__qualname__.encode("utf-8"))
            item(v.value)
        elif is_dataclass(t):
            feed(b"c", (t.__module__ + "." + t.__qualname__).encode("utf-8"))
            item(tuple((f.name, getattr(v, f.name)) for f in fields(t)))
        else:
            raise TypeError("unknown evidence input: " + t.__name__)

    item(data)
    return h.hexdigest()
