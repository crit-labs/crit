"""Whether a package's plugins call Core as this Core is called, read from their source and run by nobody.

An engine's package carries copies of its plugins, but Core and the kernels are the installed crit's. An engine built
before an interface of theirs changed still passes every check of its slots and facts, loads, and fails on the first
request that reaches the call. So check_package (crit_core.engine) reads the plugins' source against Core's own source:

- a name imported from Core that is no longer there;
- a call to a function or class of Core with arguments its signature does not take;
- a row given to StepBatch.build that is not device.ROW.

It reports only what the source says plainly. A call through a variable, an object's method or a star argument is not
judged, and neither is an import a plugin makes under a `try` that expects it to fail, nor a plugin's tests.
"""
import ast
import functools
from pathlib import Path

LIBRARIES = ("crit_core", "crit_plugins", "crit_models", "crit_kernels", "crit_kcore")
SKIPPED = ("tests", "__pycache__")
CONFORMANCE = "conformance.py"   # a plugin's check of its bits, which its tests run and no engine does


def _library_file(module):
    """The source file of a module of LIBRARIES, found without importing it; None where this Python has none."""
    from importlib.util import find_spec
    root, *rest = module.split(".")
    if root not in LIBRARIES:
        return None
    try:
        spec = find_spec(root)
    except (ImportError, ValueError):
        return None
    for place in (spec.submodule_search_locations or ()) if spec else ():
        path = Path(place, *rest)
        for found in (path / "__init__.py", path.with_suffix(".py") if rest else path / "__init__.py"):
            if found.is_file():
                return found
    return None


def _top_level(body):
    """The statements a module or class runs as it is made, the branches of its ifs, trys and withs among them."""
    for node in body:
        yield node
        for name in ("body", "orelse", "finalbody"):
            if isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                yield from _top_level(getattr(node, name, None) or [])
        for handler in getattr(node, "handlers", ()):
            yield from _top_level(handler.body)


@functools.lru_cache(maxsize=None)
def _library(module):
    """What a module of Core defines: {name: its definition node, or None for any other name}; None for a module that
    is not there, and "open" for one whose names its source does not list (a star import, a module __getattr__)."""
    path = _library_file(module)
    if path is None:
        return None
    names = {}
    for node in _top_level(ast.parse(path.read_text(encoding="utf-8")).body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = node if node.name not in names else None   # defined twice: either may be the one
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    return "open"
                source = _absolute(module, path, node) if isinstance(node, ast.ImportFrom) else None
                names[alias.asname or alias.name.split(".")[0]] = (source, alias.name) if source else None
        else:
            for found in ast.walk(node):
                if isinstance(found, ast.Name) and isinstance(found.ctx, ast.Store):
                    names[found.id] = None
    return "open" if "__getattr__" in names else names


def _absolute(module, path, node):
    """The module an ImportFrom in `module` (at `path`) names, its leading dots resolved."""
    if not node.level:
        return node.module
    parts = module.split(".")
    parts = parts[:len(parts) - node.level + (path.name == "__init__.py")]
    return ".".join(parts + ([node.module] if node.module else []))


def _resolve(module, name):
    """(whether Core has `name` in `module`, its definition node or None where the source does not say)."""
    for _ in range(8):   # a name handed on from module to module
        found = _library(module)
        if found is None:
            return module.split(".")[0] not in LIBRARIES or _library_file(module.split(".")[0]) is None, None
        if found == "open":
            return True, None
        if name not in found:
            return _library_file(f"{module}.{name}") is not None, None
        if not isinstance(found[name], tuple):
            return True, found[name]
        module, name = found[name]
        if module.split(".")[0] not in LIBRARIES:
            return True, None
    return True, None


def _expects_failure(node):
    """Whether a try's handlers take a missing import or name."""
    for handler in node.handlers:
        caught = [handler.type] if not isinstance(handler.type, ast.Tuple) else handler.type.elts
        for kind in caught:
            if kind is None or getattr(kind, "id", "") in ("ImportError", "ModuleNotFoundError", "AttributeError",
                                                            "Exception", "BaseException", "TypeError"):
                return True
    return False


def _signature(node):
    """(the arguments a call to a definition binds, whether a first one is bound already), or None where its source does
    not say what a call takes (a decorated function or class, a class without an __init__ of its own)."""
    if isinstance(node, ast.ClassDef):
        if node.decorator_list or node.keywords:
            return None
        node = next((item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "__init__"), None)
        return (node.args, True) if node is not None and not node.decorator_list else None
    if isinstance(node, ast.FunctionDef):
        kinds = [getattr(item, "id", None) for item in node.decorator_list]
        if not kinds:
            return node.args, False
        if kinds in (["classmethod"], ["staticmethod"]):
            return node.args, kinds == ["classmethod"]
    return None


def _refused(call, node):
    """Why a definition does not take a call's arguments, or None."""
    found = _signature(node)
    if found is None:
        return None
    args, bound = found
    places = [arg.arg for arg in args.posonlyargs + args.args][bound:]
    named = {keyword.arg for keyword in call.keywords}
    starred = any(isinstance(arg, ast.Starred) for arg in call.args)
    if not starred and args.vararg is None and len(call.args) > len(places):
        return f"takes {len(places)} arguments, not {len(call.args)}"
    if args.kwarg is None:
        unknown = sorted(named - {None} - set(places) - {arg.arg for arg in args.kwonlyargs})
        if unknown:
            return f"takes no {', '.join(unknown)}"
    if starred or None in named:
        return None
    needed = places[len(call.args):len(places) - len(args.defaults)] if args.defaults else places[len(call.args):]
    needed += [arg.arg for arg, default in zip(args.kwonlyargs, args.kw_defaults) if default is None]
    missing = [name for name in needed if name not in named]
    return f"needs {', '.join(missing)}" if missing else None


def _rows(call):
    """The tuples a call's first argument writes out as rows: a list's elements, or a comprehension's."""
    first = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "rows"), None)
    written = first.elts if isinstance(first, (ast.List, ast.Tuple)) else \
        [first.elt] if isinstance(first, (ast.ListComp, ast.GeneratorExp)) else []
    return [row for row in written if isinstance(row, ast.Tuple)
            and not any(isinstance(item, ast.Starred) for item in row.elts)]


class _Reader(ast.NodeVisitor):
    """One plugin file's imports of Core and its calls through them."""

    def __init__(self):
        self.names, self.found, self._expected = {}, [], 0

    def visit_Try(self, node):
        expected = _expects_failure(node)
        self._expected += expected
        for item in node.body:
            self.visit(item)
        self._expected -= expected
        for item in [*node.handlers, *node.orelse, *node.finalbody]:
            self.visit(item)

    def visit_ImportFrom(self, node):
        if node.level or not node.module or node.module.split(".")[0] not in LIBRARIES:
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            there, definition = _resolve(node.module, alias.name)
            module = f"{node.module}.{alias.name}"
            is_module = definition is None and _library_file(module) is not None
            self.names[alias.asname or alias.name] = (alias.name, module if is_module else definition)
            if not there and not self._expected:
                self.found.append((node.lineno, f"{node.module} has no {alias.name}"))

    def visit_Call(self, node):
        self.generic_visit(node)
        said, definition = self._called(node.func)
        if definition is None or self._expected:
            return
        why = _refused(node, definition)
        if why:
            self.found.append((node.lineno, f"{said} {why}"))
        elif said == "StepBatch.build":
            from .device import ROW
            for row in _rows(node):
                if len(row.elts) != len(ROW):
                    self.found.append((row.lineno, f"{said} takes rows of ({', '.join(ROW)}), not of {len(row.elts)} "
                                                   "values"))

    def _called(self, func):
        """(what a call names, the definition in Core it reaches), the second None where the source does not say."""
        if isinstance(func, ast.Name):
            said, target = self.names.get(func.id, (None, None))
            return said, target if isinstance(target, ast.AST) else None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            said, target = self.names.get(func.value.id, (None, None))
            if isinstance(target, str):
                there, definition = _resolve(target, func.attr)
                if not there and not self._expected:
                    self.found.append((func.lineno, f"{target} has no {func.attr}"))
                return f"{said}.{func.attr}", definition
            if isinstance(target, ast.ClassDef):
                method = next((item for item in target.body if isinstance(item, ast.FunctionDef)
                               and item.name == func.attr and item.decorator_list), None)
                return f"{said}.{func.attr}", method
        return None, None


def _folders(manifest, through=()):
    """The folders a selected plugin's code comes from: its own, and those of the sources it declares, whose own
    sources come with them where they are plugins."""
    from .manifest import load_manifest, source_plugin
    folder = Path(manifest["folder"]).resolve()
    yield folder
    for source in manifest["sources"].values():
        place = Path(source["folder"]).resolve()
        if source_plugin(source) and place not in (*through, folder):
            yield from _folders(load_manifest(place), (*through, folder))
        else:
            yield place


def problems(manifests, root):
    """What the plugins of `manifests` and the sources they declare ask of Core that this Core does not give, as
    ["FILE:LINE: what"], each file named from `root`."""
    root, found = Path(root).resolve(), []
    folders = {folder for manifest in manifests for folder in _folders(manifest)}
    for path in sorted({path for folder in folders for path in folder.rglob("*.py")}):
        relative = path.relative_to(root) if path.is_relative_to(root) else path
        if any(part in SKIPPED for part in relative.parts) or path.name == CONFORMANCE:
            continue
        text = path.read_text(encoding="utf-8")
        if not any(name in text for name in LIBRARIES):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError as error:
            found.append(f"{relative.as_posix()}:{error.lineno}: {error.msg}")
            continue
        reader = _Reader()
        reader.visit(tree)
        found += [f"{relative.as_posix()}:{line}: {what}" for line, what in sorted(set(reader.found))]
    return found
