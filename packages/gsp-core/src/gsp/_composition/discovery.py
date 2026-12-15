"""Lazy, installed-only provenance for the optional offscreen session.

The existing entry point owns provider construction and compatibility. At opt-in
we read only wheel members. A newly needed member executes the checked source
bytes, independently of any interpreter bytecode cache.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING
from os import PathLike

if TYPE_CHECKING:
    from _typeshed.importlib import PathEntryFinderProtocol
import base64
import builtins
from dataclasses import dataclass
import hashlib
import json
import inspect
from importlib import machinery, metadata, util
from os import getpid
from pathlib import Path
import sys
from threading import current_thread
from types import CodeType, FunctionType, ModuleType

from .. import backends
from .evidence import require, sha
from .authority import Dispatch
from .session import _Bindings, _Session


@dataclass(frozen=True)
class _Member:
    name: str
    path: Path
    source: bytes
    code: CodeType

    def verify(self) -> None:
        require(
            self.path.resolve() == self.path and self.path.read_bytes() == self.source,
            f"changed installed member {self.name}",
        )


type _Files = dict[str, tuple[Path, bytes]]
type _Origins = tuple[tuple[str, PathEntryFinderProtocol | None], ...]
type _Operations = tuple[
    tuple[str, FunctionType, CodeType, tuple[object, ...] | None, dict[str, object] | None], ...
]


def _root(dist: metadata.Distribution) -> Path:
    location = dist.locate_file("")
    if not isinstance(location, (str, PathLike)):
        raise TypeError("installed distribution requires a filesystem path")
    return Path(location).resolve()


def _members(dist: metadata.Distribution, paths: Collection[str]) -> _Files:
    root = _root(dist)
    found = {}
    for entry in dist.files or ():
        key = entry.as_posix()
        if key not in paths:
            continue
        path = (root / key).resolve()
        require(
            path == root / key and path.is_relative_to(root) and key not in found,
            "invalid member origin",
        )
        data = path.read_bytes()
        encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        require(
            entry.size == len(data)
            and entry.hash is not None
            and entry.hash.mode == "sha256"
            and entry.hash.value == encoded,
            "unverified installed member",
        )
        found[key] = (path, data)
    require(set(found) == set(paths), "incomplete wheel installation")
    return found


class _ExecutionFiles:
    """Check trusted startup modules against the installed wheel and detect file drift."""

    def __init__(self, distribution: str, modules: tuple[ModuleType, ...]) -> None:
        owners = tuple(metadata.distributions(name=distribution))
        require(len(owners) == 1, "ambiguous installed module ownership")
        dist = owners[0]
        self.root = _root(dist)
        records = [
            item
            for item in dist.files or ()
            if item.name == "RECORD" and item.parent.name.endswith(".dist-info")
        ]
        require(len(records) == 1, "missing installed record")
        self.record = Path(records[0].locate())
        require(
            self.record.resolve() == self.record and self.record.is_relative_to(self.root),
            "unowned installed record",
        )
        self.stamp = sha(self.record.read_bytes())
        members = {}
        for module in modules:
            require(
                type(module) is ModuleType and type(module.__file__) is str,
                "invalid startup module",
            )
            assert module.__file__ is not None
            file = Path(module.__file__)
            require(file.is_relative_to(self.root), "unowned startup module")
            members[file.relative_to(self.root).as_posix()] = (module.__name__, module)
        files = _members(dist, members)
        self.members = tuple((*owner, *files[key]) for key, owner in members.items())
        self.verify()

    def verify(self) -> None:
        require(
            self.record.resolve() == self.record and sha(self.record.read_bytes()) == self.stamp,
            "changed startup record",
        )
        for name, module, path, data in self.members:
            require(
                sys.modules.get(name) is module
                and vars(module).get("__file__") == str(path)
                and path.resolve() == path
                and path.read_bytes() == data,
                "changed startup input " + name,
            )


def _core_files() -> _ExecutionFiles:
    from ..protocol import figure_composition
    from . import authority, blend, evidence, observations, session

    return _ExecutionFiles(
        "gsp-core",
        (
            sys.modules[__name__],
            authority,
            blend,
            evidence,
            observations,
            session,
            backends,
            figure_composition,
        ),
    )


def _function(fn: object, code: CodeType, module: ModuleType) -> None:
    require(
        type(fn) is FunctionType
        and fn.__code__ == code
        and fn.__globals__ is vars(module)
        and getattr(fn, "__builtins__") is vars(builtins)
        and fn.__closure__ is None
        and fn.__module__ == module.__name__
        and fn.__qualname__ == code.co_qualname,
        "unverified provider dispatch",
    )


def _origins(members: tuple[_Member, ...]) -> _Origins:
    """Populate lookup cache during trusted startup, without importing providers."""
    for member in members:
        paths = None if "." not in member.name else [str(member.path.parent)]
        spec = machinery.PathFinder.find_spec(member.name, paths)
        require(
            spec is not None
            and type(spec.loader) is machinery.SourceFileLoader
            and spec.origin == str(member.path)
            and spec.loader.path == spec.origin,
            "provider shadow or non-file origin",
        )
    roots = (*sys.path, str(members[0].path.parent))
    return tuple((key, sys.path_importer_cache.get(key)) for key in roots)


def _cached(origins: _Origins) -> None:
    require(
        all(sys.path_importer_cache.get(key) is finder for key, finder in origins),
        "changed provider import cache",
    )


def _module(
    member: _Member, parent: ModuleType | None, *, child: _Member | None = None
) -> ModuleType:
    """Standard module creation using the authenticated source instead of .pyc."""
    name = member.name
    leaf = name.rpartition(".")[2]
    # Do not dispatch a newly installed finder or execute a cached bytecode file.
    location = str(member.path)
    loader = machinery.SourceFileLoader(name, location)
    spec = util.spec_from_file_location(name, location, loader=loader)
    require(
        spec is not None
        and type(spec.loader) is machinery.SourceFileLoader
        and spec.origin == str(member.path)
        and spec.loader.path == spec.origin,
        "provider module shadowed or unloaded",
    )
    assert spec is not None
    if parent is None:
        require(
            spec.submodule_search_locations == [str(member.path.parent)],
            "ambiguous provider package",
        )
    if name in sys.modules:
        module = sys.modules[name]
        require(
            type(module) is ModuleType
            and vars(module).get("__name__") == name
            and type(vars(module).get("__file__")) is str
            and vars(module)["__file__"] == str(member.path)
            and type(vars(module).get("__package__")) is str
            and vars(module)["__package__"] == name.partition(".")[0]
            and vars(module).get("__builtins__") is vars(builtins)
            and type(vars(module).get("__spec__")) is machinery.ModuleSpec
            and module.__spec__ is not None
            and module.__spec__.origin == str(member.path)
            and not getattr(module.__spec__, "_initializing", False)
            and type(module.__loader__) is machinery.SourceFileLoader
            and module.__spec__.loader is module.__loader__
            and module.__loader__.path == str(member.path)
            and (parent is None or vars(parent).get(leaf) is module),
            "unverified preloaded provider module",
        )
        if parent is None:
            require(
                type(vars(module).get("__path__")) is list
                and all(type(k) is str for k in vars(module)["__path__"])
                and vars(module)["__path__"] == [str(member.path.parent)],
                "wrong provider package origin",
            )
        return module
    require(parent is None or leaf not in vars(parent), "unowned provider attribute")
    module = util.module_from_spec(spec)
    require(type(module) is ModuleType and name not in sys.modules, "provider import collision")
    # Register only a new module, as required by dataclasses and relative imports.
    # A failed load permanently disables this binding. No retry or replacement.
    sys.modules[name] = module
    try:
        if child is not None:
            _module(child, module)
        exec(member.code, vars(module))  # noqa: S102
        require(sys.modules.get(name) is module, "changed provider module")
        if parent is not None:
            require(leaf not in vars(parent), "provider module collision")
            setattr(parent, leaf, module)
    except BaseException:
        if child is not None and sys.modules.get(child.name) is vars(module).get(
            child.name.rpartition(".")[2]
        ):
            sys.modules.pop(child.name, None)
        if sys.modules.get(name) is module:
            del sys.modules[name]
        raise
    return module


def _code(module: ModuleType, member: _Member, names: tuple[str, ...]) -> None:
    for name in names:
        obj: object = module
        code = member.code
        path = name.split(".")
        for index, part in enumerate(path):
            target = vars(obj).get(part)
            candidates = [c for c in code.co_consts if type(c) is CodeType and c.co_name == part]
            require(len(candidates) == 1, "missing provider operation")
            code = candidates[0]
            if index < len(path) - 1:
                require(
                    type(target) is type
                    and target.__module__ == member.name
                    and target.__name__ == part,
                    "provider type mismatch",
                )
            else:
                _function(target, code, module)
            obj = target


def _ops(module: ModuleType) -> _Operations:
    return tuple(
        (name, fn, fn.__code__, fn.__defaults__, fn.__kwdefaults__)
        for name, fn in vars(module).items()
        if type(fn) is FunctionType
    )


class _ImportInputs:
    """Bind the dependencies used by verified modules before first execution."""

    def __init__(self) -> None:
        # The checked adapter source imports these at module scope. A post-load
        # snapshot cannot authenticate the decorators or lock factories it used.
        from importlib import import_module

        names = {
            "base64": "b64encode b64decode urlsafe_b64encode",
            "builtins": "exec __import__ __build_class__ compile vars type isinstance issubclass",
            "ctypes": "POINTER alignment byref c_void_p cast sizeof string_at _SimpleCData",
            "dataclasses": "dataclass fields is_dataclass replace _process_class _init_fn",
            "enum": "Enum",
            "hashlib": "sha256 file_digest",
            "importlib": "import_module metadata",
            "importlib.metadata": "distribution distributions",
            "json": "dumps loads",
            "math": "ceil isfinite",
            "numpy": "abs all any array array_equal ascontiguousarray cumsum empty empty_like finfo flatnonzero frombuffer max packbits stack where zeros",
            "os": "getpid",
            "pathlib": "Path",
            "re": "sub",
            "struct": "pack unpack_from",
            "tempfile": "TemporaryDirectory",
            "threading": "Lock current_thread",
            "types": "FunctionType MappingProxyType ModuleType",
            "zlib": "decompressobj",
        }
        self.modules = tuple((name, import_module(name)) for name in names)
        self.operations: list[tuple[ModuleType, str, object, CodeType | None]] = []
        for name, module in self.modules:
            for key in names[name].split():
                operation = vars(module)[key]
                self.operations.append(
                    (
                        module,
                        key,
                        operation,
                        operation.__code__ if type(operation) is FunctionType else None,
                    )
                )
        self.verify()

    def verify(self) -> None:
        for name, module in self.modules:
            require(sys.modules.get(name) is module, "changed provider import " + name)
        for module, key, operation, code in self.operations:
            require(
                vars(module).get(key) is operation
                and (
                    code is None or (type(operation) is FunctionType and operation.__code__ is code)
                ),
                "changed provider dependency " + key,
            )


class _Installed:
    dispatch: Dispatch

    def __init__(self, name: str) -> None:
        self.pid, self.owner = getpid(), current_thread()
        self.startup = (tuple(sys.path), tuple(sys.meta_path), tuple(sys.path_hooks))
        self.functions = tuple(
            (
                obj,
                key,
                inspect.getattr_static(obj, key),
                getattr(inspect.getattr_static(obj, key), "__code__", None),
            )
            for obj, key in [
                (backends, "_entry_points_by_name"),
                (backends, "_entry_points"),
                (backends, "_load_provider"),
                (metadata, "entry_points"),
                (metadata.EntryPoint, "load"),
                (util, "module_from_spec"),
                (util, "spec_from_file_location"),
                (machinery, "SourceFileLoader"),
                (machinery.SourceFileLoader, "__init__"),
                (machinery.SourceFileLoader, "create_module"),
                (machinery.PathFinder, "find_spec"),
                (builtins, "exec"),
                (builtins, "__import__"),
                (hashlib, "sha256"),
                (Path, "read_bytes"),
            ]
        )
        from . import authority, blend, evidence, observations
        from ..protocol import figure_composition

        self.authority = Dispatch(
            sys.modules[__name__],
            backends,
            sys.modules[_Session.__module__],
            authority,
            blend,
            evidence,
            observations,
            figure_composition,
        )
        self.import_inputs = _ImportInputs()
        self.core_files = _core_files()
        entry = backends._entry_points_by_name().get(name)
        package = "gsp_" + name
        expected = package + ".plugin:get_provider"
        require(
            type(entry) is metadata.EntryPoint and entry.value == expected,
            "optional composition provider missing",
        )
        assert entry is not None
        self.entry = entry
        dist = self.entry.dist
        require(
            dist is not None and dist.name == "gsp-" + name,
            "unexpected composition provider distribution",
        )
        assert dist is not None
        root = _root(dist)
        providers = [d for d in metadata.distributions(name=dist.name)]
        require(
            len(providers) == 1 and _root(providers[0]) == root,
            "ambiguous provider installation",
        )
        self.entry_identity = (self.entry.name, self.entry.value, self.entry.group, dist)
        self.name = name
        self.package = package
        self.metadata = tuple(
            (Path(item.locate()).resolve(), sha(Path(item.locate()).read_bytes()))
            for item in dist.files or ()
            if item.name in ("METADATA", "RECORD", "entry_points.txt")
            and item.parent.name.endswith(".dist-info")
        )
        require(
            len(self.metadata) == 3 and all(path.is_relative_to(root) for path, _ in self.metadata),
            "incomplete wheel metadata",
        )
        keys = ("__init__", "plugin", "_composition_native", "figure_composition")
        members = _members(dist, [f"{package}/{k}.py" for k in keys])
        checked = []
        for key in keys:
            path, data = members[f"{package}/{key}.py"]
            qualified = package if key == "__init__" else package + "." + key
            checked.append(
                _Member(qualified, path, data, compile(data, str(path), "exec", dont_inherit=True))
            )
        self.checked = tuple(checked)
        self.origins = _origins(self.checked)
        self.seal = (
            dist.name,
            dist.version,
            str(root),
            expected,
            tuple(sha(m.source) for m in checked),
        )
        self.loaded: (
            tuple[tuple[ModuleType, ...], type[_Session], tuple[_Operations, ...]] | None
        ) = None
        self.blocked = False

    def _verify(self) -> None:
        require(
            getpid() == self.pid and current_thread() is self.owner and not self.blocked,
            "inherited, foreign or unavailable provider binding",
        )
        paths, meta, hooks = self.startup
        require(
            tuple(sys.path) == paths
            and len(sys.meta_path) == len(meta)
            and len(sys.path_hooks) == len(hooks)
            and all(a is b for a, b in zip(sys.meta_path, meta, strict=True))
            and all(a is b for a, b in zip(sys.path_hooks, hooks, strict=True)),
            "changed provider resolution",
        )
        for obj, key, fn, code in self.functions:
            require(
                inspect.getattr_static(obj, key) is fn and getattr(fn, "__code__", None) is code,
                "changed provider loader",
            )
        _cached(self.origins)
        self.authority.verify()
        self.import_inputs.verify()
        self.core_files.verify()
        require(
            type(self.entry) is metadata.EntryPoint
            and type(self.entry.name) is str
            and type(self.entry.value) is str
            and type(self.entry.group) is str
            and (self.entry.name, self.entry.value, self.entry.group) == self.entry_identity[:3]
            and self.entry.dist is self.entry_identity[-1],
            "changed backend entry point",
        )
        _dependencies[self.name].check()
        for path, stamp in self.metadata:
            require(
                path.resolve() == path and sha(path.read_bytes()) == stamp,
                "changed distribution metadata",
            )
        for item in self.checked:
            item.verify()

    def resolve(self) -> type[_Session]:
        self._verify()
        self.blocked = True
        package, plugin, renderer, session = self.checked
        if self.loaded is not None:
            self.dispatch.verify()
        parent = _module(package, None)
        require(
            "__getattr__" not in vars(parent)
            and "__path__" in vars(parent)
            and type(vars(parent).get("__version__")) is str
            and vars(parent)["__version__"] == self.seal[1],
            "unexpected provider package",
        )
        provider = _module(plugin, parent)
        cls_name = self.name.capitalize() + "Provider"
        _code(
            provider,
            plugin,
            (
                "get_provider",
                cls_name + ".describe",
                cls_name + "._composition_type",
                cls_name + ".probe",
                cls_name + ".open_session",
            ),
        )
        cls = vars(provider)[cls_name]
        # describe() reads this module constant before compatibility checks.
        # Compare plain data with the compiled wheel literal, without invoking
        # iteration or equality on a replacement supplied by a source script.
        declared = vars(provider).get("_DECLARED_CAPABILITIES")
        expected_caps = [v for v in plugin.code.co_consts if type(v) is frozenset]
        require(
            type(declared) is frozenset
            and all(type(c) is str for c in declared)
            and expected_caps == [declared]
            and "__getattr__" not in vars(provider)
            and type(vars(provider).get("PLUGIN_API_VERSION")) is int,
            "changed descriptor authority",
        )
        require(
            cls.__bases__ == (object,)
            and "__new__" not in vars(cls)
            and "__init__" not in vars(cls)
            and "__getattribute__" not in vars(cls)
            and "__getattr__" not in vars(cls)
            and "__setattr__" not in vars(cls)
            and "__del__" not in vars(cls)
            and vars(provider).get("PLUGIN_API_VERSION") == backends.PLUGIN_API_VERSION
            and vars(provider).get("BackendDescriptor") is backends.BackendDescriptor,
            "provider constructor or descriptor changed",
        )
        if self.loaded is None:
            # Previously loaded composition renderers require an earlier binding receipt.
            require(
                renderer.name not in sys.modules and session.name not in sys.modules,
                "composition module loaded outside verified discovery",
            )
        self.import_inputs.verify()
        backend = _module(renderer, parent)
        module = _module(session, parent)
        require(
            vars(module).get("_renderer") is backend
            and vars(module).get("_Session") is _Session
            and vars(module).get("_Bindings") is _Bindings,
            "unpaired provider dependencies",
        )
        session_name = self.name.capitalize() + "FigureCompositionSession"
        _code(module, session, (session_name + ".__init__",))
        session_type: type[_Session] = vars(module)[session_name]
        require(
            session_type.__bases__ == (_Session,) and session_type.backend_name == self.name,
            "wrong provider session",
        )
        bindings = vars(module).get("_BINDINGS")
        require(
            type(bindings) is _Bindings and bindings.module is backend,
            "incorrect constructor binding",
        )
        assert bindings is not None
        bindings.verify()
        modules = (parent, provider, backend, module)
        if self.loaded is None:
            self.dispatch = Dispatch(*modules)
            self.loaded = (modules, session_type, tuple(_ops(m) for m in modules))
        originals, expected, operations = self.loaded
        require(
            session_type is expected
            and all(m is old for m, old in zip(modules, originals, strict=True)),
            "replaced composition module",
        )
        for m, ops in zip(modules, operations, strict=True):
            for name, fn, code, defaults, kwdefaults in ops:
                require(
                    vars(m).get(name) is fn
                    and fn.__code__ is code
                    and fn.__defaults__ is defaults
                    and fn.__kwdefaults__ is kwdefaults,
                    "changed provider dispatch",
                )
        instance = backends._load_provider(
            self.entry, verified_factory=vars(provider)["get_provider"]
        )
        require(
            type(instance) is cls
            and not vars(instance)
            and getattr(instance, "_composition_type")() is session_type,
            "untrusted session factory",
        )
        self.blocked = False
        self._verify()
        return session_type


def pin_default(name: str) -> _Installed:
    """Bind the conventional installed offscreen provider without importing it."""
    require(type(name) is str and name.isidentifier(), "invalid native provider name")
    binding = _Installed(name)
    pin_dependency(binding.name)
    return binding


def _module_file(package: str, key: str, members: _Files) -> _Member:
    name = package if key == "__init__" else package + "." + key
    path, data = members[f"{package}/{key}.py"]
    return _Member(name, path, data, compile(data, str(path), "exec", dont_inherit=True))


class _Dependency:
    """Installed raw binding bytes. No runtime import or probing at pin time."""

    def __init__(self, package: str) -> None:
        import ctypes
        import os
        import platform

        require(package.isidentifier() and sys.platform == "linux", "unsupported raw binding")
        self.name = package
        self.pid = getpid()
        self.thread = current_thread()
        self.imports = (tuple(sys.path), tuple(sys.meta_path), tuple(sys.path_hooks))
        self.functions = tuple(
            (obj, key, inspect.getattr_static(obj, key))
            for obj, key in (
                (builtins, "exec"),
                (builtins, "__import__"),
                (ctypes, "CDLL"),
                (ctypes, "cdll"),
                (ctypes.cdll, "LoadLibrary"),
                (ctypes.CDLL, "__init__"),
                (ctypes, "_dlopen"),
                (ctypes, "cast"),
                (ctypes, "sizeof"),
                (ctypes, "addressof"),
                (ctypes, "_CFuncPtr"),
                (ctypes.CDLL, "__getattr__"),
                (ctypes.CDLL, "__getitem__"),
                (metadata, "distribution"),
                (ctypes, "c_void_p"),
                (ctypes, "c_char_p"),
                (ctypes.c_void_p, "from_param"),
                (ctypes.c_void_p, "__new__"),
                (ctypes.c_char_p, "__new__"),
                (ctypes.c_char_p, "from_param"),
                (ctypes.c_char_p, "__repr__"),
                (metadata, "distributions"),
                (Path, "resolve"),
                (Path, "stat"),
                (Path, "open"),
                (hashlib, "sha256"),
                (hashlib, "file_digest"),
                (platform, "system"),
                (Path, "read_bytes"),
                (os, "environ"),
                (machinery.PathFinder, "find_spec"),
                (util, "module_from_spec"),
                (util, "spec_from_file_location"),
                (machinery, "SourceFileLoader"),
                (machinery.SourceFileLoader, "__init__"),
                (machinery.SourceFileLoader, "create_module"),
            )
        )
        # The provider inspects actual ABI fields at first use. Pin the
        # scalar types now to catch hooks added between opt-in and that use.
        self.ctypes = ctypes
        self.scalars = tuple(
            (name, value, tuple(vars(value).items()))
            for name, value in vars(ctypes).items()
            if name.startswith("c_")
            and isinstance(value, type)
            and issubclass(value, ctypes._SimpleCData)
        )
        self.scalar_methods = tuple(
            (method, method.__code__)
            for _, _, members in self.scalars
            for _, method in members
            if type(method) is FunctionType
        )
        self.codes = tuple(
            (fn, fn.__code__) for _, _, fn in self.functions if type(fn) is FunctionType
        )
        distributions = list(metadata.distributions(name=package))
        require(
            len(distributions) == 1 and distributions[0].name == package,
            "absent or ambiguous binding distribution",
        )
        dist = distributions[0]
        (self.record,) = [
            Path(item.locate()).resolve()
            for item in dist.files or ()
            if item.name == "RECORD" and item.parent.name.endswith(".dist-info")
        ]
        self.record_sha = sha(self.record.read_bytes())
        # Provider-owned declarative identities keep binding-specific symbols,
        # layouts and ABI checks out of the protocol and discovery API.
        manifest = f"gsp_{package}/_composition_binding.json"
        provider = metadata.distribution(f"gsp-{package}")
        self.profile_file, raw = _members(provider, [manifest])[manifest]
        self.profile_sha = sha(raw)
        profile = json.loads(raw)
        require(
            profile["profile"] == "gsp.raw-figure-binding.v1" and profile["package"] == package,
            "invalid provider binding profile",
        )
        self.keys: tuple[str, ...] = tuple(profile["modules"])
        self.package_checks: tuple[str, ...] = tuple(profile["package_checks"])
        self.binding_checks: tuple[str, ...] = tuple(profile["binding_checks"])
        self.entry: str = profile["entry"]
        self.symbol: str = profile["symbol"]
        self.override: str = profile["override"]
        require(
            len(self.keys) == len(set(self.keys)) == 4
            and self.keys[0] == "__init__"
            and self.package_checks
            and self.binding_checks
            and all(
                type(k) is str and k.isidentifier()
                for k in (
                    *self.keys,
                    *self.package_checks,
                    *self.binding_checks,
                    self.entry,
                    self.symbol,
                    self.override,
                )
            ),
            "malformed binding member",
        )
        filename = profile["library"]
        require(
            type(filename) is str and Path(filename).name == filename and filename.endswith(".so"),
            "unverified library name",
        )
        lib = f"{package}/{filename}"
        members = _members(dist, [lib, *(f"{package}/{key}.py" for key in self.keys)])
        self.library, blob = members.pop(lib)
        self.library_sha = sha(blob)
        self.checked = tuple(_module_file(package, key, members) for key in self.keys)
        self.origins = _origins(self.checked)
        self.loaded: tuple[ModuleType, ...] | None = None
        self.blocked = False

    def check(self) -> None:
        import os

        require(
            self.pid == getpid() and current_thread() is self.thread and not self.blocked,
            "inherited, foreign or unavailable raw binding",
        )
        paths, meta, hooks = self.imports
        require(
            tuple(sys.path) == paths
            and len(sys.meta_path) == len(meta)
            and len(sys.path_hooks) == len(hooks)
            and all(a is b for a, b in zip(sys.meta_path, meta, strict=True))
            and all(a is b for a, b in zip(sys.path_hooks, hooks, strict=True)),
            "changed binding resolution",
        )
        _cached(self.origins)
        for obj, key, fn in self.functions:
            require(inspect.getattr_static(obj, key) is fn, "changed native loader")
        require(sys.modules.get("ctypes") is self.ctypes, "changed ctypes module")
        for name, value, members in self.scalars:
            actual = vars(value)
            require(
                vars(self.ctypes).get(name) is value
                and len(actual) == len(members)
                and all(key in actual and actual[key] is old for key, old in members),
                "changed native scalar",
            )
        for fn, code in (*self.codes, *self.scalar_methods):
            require(fn.__code__ is code, "changed native loader code")
        require(
            os.environ.get(self.override) in (None, "", str(self.library)),
            "unverified library override",
        )
        require(
            self.record.resolve() == self.record
            and sha(self.record.read_bytes()) == self.record_sha,
            "changed binding record",
        )
        require(
            self.profile_file.resolve() == self.profile_file
            and sha(self.profile_file.read_bytes()) == self.profile_sha,
            "changed provider binding profile",
        )
        for member in self.checked:
            member.verify()

    def load(self, member: str) -> ModuleType:
        self.check()
        require(member in self.keys[2:], "unsupported dependency member")
        self.blocked = True
        init, run, api, raw = self.checked
        if not self.loaded:
            require(
                self.library.resolve() == self.library
                and sha(self.library.read_bytes()) == self.library_sha,
                "changed installed library",
            )
        package = _module(init, None, child=run)
        _code(package, init, self.package_checks)
        helper = sys.modules.get(run.name)
        require(
            type(helper) is ModuleType
            and vars(helper).get("__file__") == str(run.path)
            and vars(package).get(self.entry) is vars(helper).get(self.entry),
            "unverified package entry",
        )
        assert helper is not None
        _code(helper, run, (self.entry,))
        binding = _module(api, package)
        _code(binding, api, self.binding_checks)
        public = _module(raw, package)
        require(
            self.symbol in vars(binding)
            and vars(public).get(self.symbol) is vars(binding)[self.symbol],
            "unpaired raw binding",
        )
        modules = (package, helper, binding, public)
        if self.loaded is None:
            self.loaded = modules
        require(all(a is b for a, b in zip(self.loaded, modules, strict=True)), "replaced binding")
        self.blocked = False
        self.check()
        return binding if member == self.keys[2] else public


_dependencies: dict[str, _Dependency] = {}


def pin_dependency(package: str) -> None:
    """Pin installed binding inputs before handling any source data."""
    require(type(package) is str and package.isidentifier(), "invalid binding package")
    if package in _dependencies:
        _dependencies[package].check()
    else:
        _dependencies[package] = _Dependency(package)


def checked_dependency(package: str, member: str) -> ModuleType:
    """Load a pinned raw binding or refuse when no trusted activation exists."""
    require(
        type(package) is str and type(member) is str and package in _dependencies,
        "unbound native runtime",
    )
    return _dependencies[package].load(member)
