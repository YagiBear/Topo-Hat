import ast
from pathlib import Path

import itm_pybind
from itm_pybind import _native


def _stub_names():
    tree = ast.parse((Path(itm_pybind.__file__).parent / "_native.pyi").read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
    return {n for n in names if not n.startswith("_")}


def test_stub_matches_native_module():
    native = {n for n in dir(_native) if not n.startswith("_")}
    assert _stub_names() == native


def test_everything_native_is_exported_at_top_level():
    for name in (n for n in dir(_native) if not n.startswith("_")):
        assert getattr(itm_pybind, name) is getattr(_native, name)
        assert name in itm_pybind.__all__


def test_version_is_0_2_0():
    assert itm_pybind.__version__ == "0.2.0"


def test_every_public_callable_and_class_has_a_docstring():
    for name in (n for n in dir(_native) if not n.startswith("_")):
        obj = getattr(_native, name)
        if not (callable(obj) or isinstance(obj, type)):
            continue
        lines = (obj.__doc__ or "").splitlines()
        body = " ".join(lines[1:] if lines and "(" in lines[0] else lines).strip()
        assert len(body) > 20, name
