#!/usr/bin/env python3
"""Check that two source trees differ in docstrings and comments only, module by module.

Each Python file under the package directory of both trees is parsed, the docstrings are taken out
(the first statement of a module, class or function when it is a string constant), and the two
syntax trees are compared as ``ast.dump`` gives them.  Comments and layout never reach the syntax
tree, so a file whose code is unchanged compares equal however its docstrings, comments or line
breaks moved.  For klip-tpe's documentation commits, such as ``9d9dc3f`` on top of ``be41609``.

Usage
-----
python tools/doc_only_check.py OLD_DIR NEW_DIR [--package klip_tpe]

Returns
-------
stdout
    One line per file that differs in code, is only in one tree, or fails to parse, then a count of
    the files compared and of those with docstring changes only.
status : int
    0 when every file's code is the same in both trees, 1 otherwise.
"""

import argparse
import ast
import os
import sys


def strip_docstrings(tree):
    """Take the docstrings out of a parsed module, in place.

    Parameters
    ----------
    tree : ast.Module
        The parsed module.

    Returns
    -------
    tree : ast.Module
        The same module, each module, class and function body without a leading string constant.
        A body left empty gets ``pass``, so the tree still compiles.
    """
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def code_dump(path):
    """Return a file's syntax tree without docstrings, as text.

    Parameters
    ----------
    path : str
        The Python file.

    Returns
    -------
    dump : str
        ``ast.dump`` of the tree after :func:`strip_docstrings`, without line numbers.
    """
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    return ast.dump(strip_docstrings(tree), include_attributes=False)


def compare(old_dir, new_dir, package="klip_tpe"):
    """Compare the code of every Python file of a package in two trees.

    Parameters
    ----------
    old_dir, new_dir : str
        The two source trees.
    package : str, default "klip_tpe"
        The package directory inside each tree.

    Returns
    -------
    lines : list of str
        One per file that differs in code, is in one tree only or fails to parse, then the count.
    ok : bool
        Whether every file is in both trees with the same code.
    """
    def files(root):
        base = os.path.join(root, package)
        out = set()
        for d, _, names in os.walk(base):
            out.update(os.path.relpath(os.path.join(d, n), base) for n in names if n.endswith(".py"))
        return out

    old, new = files(old_dir), files(new_dir)
    lines, n_same_code, n_doc_only = [], 0, 0
    for rel in sorted(old | new):
        if rel not in old or rel not in new:
            lines.append(f"only in {'the old' if rel in old else 'the new'} tree: {rel}")
            continue
        a, b = os.path.join(old_dir, package, rel), os.path.join(new_dir, package, rel)
        try:
            same = code_dump(a) == code_dump(b)
        except SyntaxError as exc:
            lines.append(f"does not parse: {rel}: {exc}")
            continue
        if not same:
            lines.append(f"code differs: {rel}")
            continue
        n_same_code += 1
        with open(a, "rb") as fa, open(b, "rb") as fb:
            if fa.read() != fb.read():
                n_doc_only += 1
    ok = len(lines) == 0
    lines.append(f"{len(old | new)} files: {n_same_code} with the same code, {n_doc_only} of them with docstring, "
                 f"comment or layout changes only")
    return lines, ok


def main(argv=None):
    """Run the check from the command line.

    Parameters
    ----------
    argv : list of str or None, default None
        The arguments, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 when every file's code is the same, 1 otherwise.
    stdout
        The lines of :func:`compare`.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("old_dir")
    ap.add_argument("new_dir")
    ap.add_argument("--package", default="klip_tpe")
    a = ap.parse_args(argv)
    lines, ok = compare(a.old_dir, a.new_dir, a.package)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
