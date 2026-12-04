"""Every gravitax import in the package, including imports inside functions, names a module that ships, and a name that the
module defines where that can be read from its source. Imports inside a try block that handles ImportError are optional."""
import ast
import pathlib

import gravitax

ROOT = pathlib.Path(gravitax.__file__).resolve().parent
PARENT = ROOT.parent


def _module_file(mod):
    p = PARENT.joinpath(*mod.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    if p.is_dir():
        return p
    return None


def _module_name(path):
    rel = path.relative_to(PARENT).with_suffix("")
    parts = list(rel.parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _defined_names(path):
    """Names bound at module level (functions, classes, assignments, imports), including inside top-level if/try blocks; None if
    the module defines __getattr__ (names cannot be read from the source)."""
    tree = ast.parse(path.read_text())
    names = set()

    def scan(body):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(n.name)
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            names.add(x.id)
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and isinstance(n.target, ast.Name):
                names.add(n.target.id)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    names.add((a.asname or a.name).split(".")[0])
            elif isinstance(n, ast.If):
                scan(n.body); scan(n.orelse)
            elif isinstance(n, ast.Try):
                scan(n.body); scan(n.orelse); scan(n.finalbody)
                for h in n.handlers:
                    scan(h.body)
            elif isinstance(n, (ast.With,)):
                scan(n.body)
    scan(tree.body)
    return None if "__getattr__" in names else names


def _optional(node, parents):
    for p in parents:
        if isinstance(p, ast.Try):
            for h in p.handlers:
                t = h.type
                caught = [t] if not isinstance(t, ast.Tuple) else list(t.elts)
                if any(isinstance(c, ast.Name) and c.id in ("ImportError", "ModuleNotFoundError", "Exception") for c in caught):
                    if any(node is x for x in ast.walk(ast.Module(body=p.body, type_ignores=[]))):
                        return True
    return False


def _imports(path):
    tree = ast.parse(path.read_text())
    mod = _module_name(path)
    is_pkg = path.name == "__init__.py"
    parents = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parents[c] = p

    def chain(n):
        out = []
        while n in parents:
            n = parents[n]
            out.append(n)
        return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] == "gravitax":
                    yield n.lineno, a.name, None, _optional(n, chain(n))
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                pkg = mod.split(".") if is_pkg else mod.split(".")[:-1]
                pkg = pkg[:len(pkg) - (n.level - 1)]
                base = ".".join(pkg + ([base] if base else []))
            if base.split(".")[0] != "gravitax":
                continue
            for a in n.names:
                yield n.lineno, base, a.name, _optional(n, chain(n))


def test_every_gravitax_import_resolves():
    missing = []
    cache = {}
    for path in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in path.parts or (ROOT / "scripts") in path.parents:
            continue
        for line, base, name, optional in _imports(path):
            if optional:
                continue
            where = f"{path.relative_to(PARENT)}:{line}"
            f = _module_file(base)
            if f is None:
                missing.append(f"{where}: module {base}")
                continue
            if name is None or name == "*" or _module_file(base + "." + name) is not None:
                continue
            if f.is_dir():
                continue
            if f not in cache:
                cache[f] = _defined_names(f)
            if cache[f] is not None and name not in cache[f]:
                missing.append(f"{where}: {base}.{name}")
    assert not missing, "\n".join(missing)
