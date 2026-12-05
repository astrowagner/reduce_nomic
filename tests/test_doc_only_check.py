"""Tests of tools/doc_only_check.py on two small trees."""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location("doc_only_check", os.path.join(HERE, "..", "tools", "doc_only_check.py"))
dc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dc)

OLD = '''"""Module."""
def f(x):
    """Old doc."""
    return x + 1  # a comment
'''
DOC_ONLY = '''"""Module, with more words."""
def f(x):
    """New doc.

    Returns
    -------
    y : int
        x plus one.
    """
    # another comment
    return x + 1
'''
CODE = '''"""Module."""
def f(x):
    """Old doc."""
    return x + 2
'''


def _tree(root, text, extra=None):
    """Write a package ``pkg`` with one module, and optionally a second.

    Parameters
    ----------
    root : pathlib.Path
        The tree's directory.
    text : str
        ``pkg/m.py``'s source.
    extra : str or None, default None
        ``pkg/n.py``'s source, None for no such file.

    Returns
    -------
    root : str
        The tree's directory.
    pkg/m.py, pkg/n.py : file
        The modules.
    """
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "m.py").write_text(text)
    if extra is not None:
        (root / "pkg" / "n.py").write_text(extra)
    return str(root)


def test_docstring_changes_only(tmp_path):
    a, b = _tree(tmp_path / "a", OLD), _tree(tmp_path / "b", DOC_ONLY)
    lines, ok = dc.compare(a, b, "pkg")
    assert ok and lines == ["1 files: 1 with the same code, 1 of them with docstring, comment or layout changes only"]


def test_code_change_and_new_file(tmp_path):
    a, b = _tree(tmp_path / "a", OLD), _tree(tmp_path / "b", CODE, extra="x = 1\n")
    lines, ok = dc.compare(a, b, "pkg")
    assert not ok
    assert "code differs: m.py" in lines and "only in the new tree: n.py" in lines
    assert dc.main([a, b, "--package", "pkg"]) == 1


def test_a_function_left_with_only_its_docstring(tmp_path):
    a = _tree(tmp_path / "a", 'def g():\n    """Only a doc."""\n')
    b = _tree(tmp_path / "b", 'def g():\n    """Another doc."""\n')
    lines, ok = dc.compare(a, b, "pkg")
    assert ok
