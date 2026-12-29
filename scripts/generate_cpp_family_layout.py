#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""Scope each variant's C++ headers in ``dxapp::v_<variant>``.

The per-variant tree under src/cpp_example (``<task>/<family>/<variant>/``) defines
its factory once per variant. ``--variant-scope ROOT`` wraps each variant's
headers in its own namespace, so any number of variants link into one program,
and comments create*() parameters their bodies do not use. ``--check`` writes
nothing and lists what is not scoped; add_model.sh and the CMake codegen
(gen_model_registry.py) rely on it.

Usage:
    python3 scripts/generate_cpp_family_layout.py --variant-scope src/cpp_example [--check]
"""
from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path


# --variant-scope ----------------------------------------------------------------------
#
# The per-variant tree defines ``dxapp::<Family>Factory`` (and any helper class) once per
# VARIANT, inline in a header. Two variants of one family linked into one program are
# then an ODR violation the linker resolves silently: it keeps one set of the weak inline
# member functions, so yolo11-s ran yolo11-n's postprocessor. Wrapping each variant's
# headers in ``dxapp::v_<variant>`` gives every copy its own mangled names. Nothing else
# in a class body changes, so the only text differences are the two namespace lines,
# the qualified name in the two entry points, a carried helper's include guard, and
# ``/*name*/`` on create*() parameters the body never uses (-Wunused-parameter).

VARIANT_SCOPE_FIX = "python3 scripts/generate_cpp_family_layout.py --variant-scope {root}"

_DXAPP_OPEN = re.compile(r"\bnamespace\s+dxapp\s*\{")
_DXAPP_OPEN_LINE = re.compile(r"namespace dxapp \{[ \t]*")
_DXAPP_CLOSE_LINE = re.compile(r"\}[ \t]*//[ \t]*namespace[ \t]+dxapp[ \t]*")
_ANY_VARIANT_NS_OPEN = re.compile(r"namespace (v_\w+) \{")
_GUARD = re.compile(r"^#ifndef[ \t]+(\w+)[ \t]*\r?\n#define[ \t]+\1\b", re.M)
_FACTORY_CLASS = re.compile(r"\bclass\s+(\w*Factory)\b\s*[:{]")
# A quote right after a hex digit is a C++14 digit separator (1'000, 0xFF'FF), not the
# start of a character literal; an L/u/U prefix is not a hex digit and still opens one.
_COMMENT_OR_LITERAL = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|(?<![0-9A-Fa-f])'(?:\\.|[^'\\\n])*'",
    re.S)
_PARAM = re.compile(r"(?P<head>.*?[\s*&])(?P<name>[A-Za-z_]\w*)(?P<tail>\s*(?:=.*)?)",
                    re.S)
# ``long long``, ``const int``, ``unsigned``: the last word is part of the type, and an
# unnamed parameter has nothing to comment.
_TYPE_WORDS = frozenset(
    "auto bool char char16_t char32_t class const double enum float int long short signed "
    "struct typename union unsigned void volatile wchar_t".split())
# Words that cannot be a whole type: ``const Foo`` is an unnamed Foo, not a Foo called Foo.
_QUALIFIERS = frozenset("class const enum register struct typename union volatile".split())
_CREATE_NAME = re.compile(r"\b(create\w*)\s*\(")
# Between a create*() parameter list and its body.
_SPECIFIERS = re.compile(
    r"(?:\s+|\bconst\b|\bvolatile\b|\boverride\b|\bfinal\b|&&?"
    r"|\bnoexcept\b(?:\s*\([^()]*\))?|->[^{;=]*)*")


def variant_namespace(variant: str) -> str:
    """``v_`` + the variant with every non-alphanumeric character replaced by ``_``."""
    return "v_" + re.sub(r"[^0-9A-Za-z]", "_", variant)


def variant_guard(variant: str) -> str:
    """The variant part of an include guard, as the per-variant factory guards spell it.

    A macro may not start with a digit, so a digit-leading variant gets ``DXAPP_``
    (``DXAPP_3DDFA_V2_MOBILENETV1_120X120_FACTORY_HPP``).
    """
    g = re.sub(r"[^0-9A-Za-z]", "_", variant).upper()
    return g if g[:1].isalpha() else "DXAPP_" + g


def _code_only(text: str) -> str:
    """``text`` with comments and literals blanked to spaces.

    Same length and same newlines, so an offset or a line number in the result is one in
    ``text``. A literal keeps its quotes.
    """
    def blank(m: re.Match) -> str:
        s = m.group(0)
        if s.startswith("/"):
            return re.sub(r"[^\n]", " ", s)
        return s[0] + " " * (len(s) - 2) + s[-1]
    return _COMMENT_OR_LITERAL.sub(blank, text)


def _closing(code: str, i: int, open_ch: str, close_ch: str) -> int | None:
    """Offset of the bracket that closes ``code[i]``."""
    depth = 0
    for k in range(i, len(code)):
        if code[k] == open_ch:
            depth += 1
        elif code[k] == close_ch:
            depth -= 1
            if depth == 0:
                return k
    return None


def _param_spans(code: str, p0: int, p1: int) -> list[tuple[int, int]]:
    """``[start, end)`` of each parameter in ``code[p0:p1]``, split at top-level commas."""
    spans, depth, start = [], 0, p0
    for k in range(p0, p1):
        ch = code[k]
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        elif ch == "," and depth == 0:
            spans.append((start, k))
            start = k + 1
    spans.append((start, p1))
    return spans


def _create_methods(text: str) -> list[tuple[str, int, int, str]]:
    """``(name, params_start, params_end, body)`` of every create*() definition.

    The same brace matching as ``role_block``, but over the comment- and literal-free
    text and with a balanced parameter list, so ``std::function<void(int)>`` parameters
    and ``const`` / ``noexcept`` / ``final`` before the body are covered too. ``body``
    is comment- and literal-free.
    """
    code = _code_only(text)
    out = []
    pos = 0
    while True:
        m = _CREATE_NAME.search(code, pos)
        if m is None:
            return out
        p0 = m.end()
        p1 = _closing(code, p0 - 1, "(", ")")
        if p1 is None:
            return out
        b0 = _SPECIFIERS.match(code, p1 + 1).end()
        if not code.startswith("{", b0):
            pos = p1 + 1          # a call or a declaration, not a definition
            continue
        b1 = _closing(code, b0, "{", "}")
        if b1 is None:
            return out
        out.append((m.group(1), p0, p1, code[b0 + 1:b1]))
        pos = b1 + 1


def _macro_text(code: str) -> str:
    """Every ``#define`` in ``code``, continuation lines included."""
    out, cont = [], False
    for line in code.split("\n"):
        s = line.strip()
        if cont or re.match(r"#\s*define\b", s):
            out.append(s)
            cont = s.endswith("\\")
    return "\n".join(out)


def _comment_unused_params(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Comment each named create*() parameter its body never names.

    ``int input_width`` -> ``int /*input_width*/``, keeping a default argument
    (``bool /*is_ort_configured*/ = false``). A name that appears only in a comment or a
    string is not a use: the compiler still warns about it. A name that a ``#define`` in
    the header mentions may be used through that macro, so it is left alone. So is an
    unnamed parameter (``long long``, ``const Foo``). Returns the new text and the
    ``(method, parameter)`` pairs that were commented.
    """
    code = _code_only(text)
    macros = _macro_text(code)
    edits = []
    done = []
    for name, p0, p1, body in _create_methods(text):
        for s0, s1 in _param_spans(code, p0, p1):
            if "/*" in text[s0:s1]:
                continue
            m = _PARAM.fullmatch(code, s0, s1)
            if not m or not m.group("head").strip():
                continue
            pname = m.group("name")
            if pname in _TYPE_WORDS \
                    or set(re.findall(r"\w+", m.group("head"))) <= _QUALIFIERS:
                continue
            used = rf"\b{re.escape(pname)}\b"
            if re.search(used, body) or re.search(used, macros):
                continue
            edits.append((m.start("name"), m.end("name"), f"/*{pname}*/"))
            done.append((name, pname))
    for n0, n1, new in reversed(edits):
        text = text[:n0] + new + text[n1:]
    return text, done


def _variant_dirs(root: Path) -> list[tuple[str, Path]]:
    """``(variant, <task>/<family>/<variant>)`` for each dir with its own factory."""
    out = []
    for fac in sorted(root.glob("*/*/*/factory/*_factory.hpp")):
        vdir = fac.parent.parent
        if vdir.relative_to(root).parts[0] == "common" \
                or fac.name != f"{vdir.name}_factory.hpp":
            continue
        out.append((vdir.name, vdir))
    return out


def _read(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _scope_header(text: str, ns: str, guard: str | None, rel: str):
    """Analyse one header of a variant's ``factory/`` directory.

    Returns ``(new_text, refusals, problems, commented, scoped, guard_renamed)``.
    ``refusals`` are shapes the rewrite will not touch (the whole run stops);
    ``problems`` are namespace problems in the CURRENT text (for ``--check``);
    ``commented`` are the unused create*() parameters in the current text.
    """
    refusals: list[str] = []
    problems: list[str] = []
    # rstrip CR so a Windows checkout still matches the LF close-line pattern.
    code_lines = [line.rstrip("\r") for line in _code_only(text).split("\n")]
    raw_lines = [line.rstrip("\r") for line in text.split("\n")]
    opens = [i for i, l in enumerate(code_lines) if _DXAPP_OPEN.search(l)]
    closes = [i for i, l in enumerate(raw_lines) if _DXAPP_CLOSE_LINE.fullmatch(l)]
    shape = None
    if len(opens) != 1 or len(closes) != 1:
        shape = (f"needs exactly one 'namespace dxapp {{' line and one "
                 f"'}}  // namespace dxapp' line (found {len(opens)} opening and "
                 f"{len(closes)} closing)")
    elif opens[0] > closes[0]:
        shape = (f"its '}}  // namespace dxapp' line ({closes[0] + 1}) comes before "
                 f"'namespace dxapp {{' ({opens[0] + 1})")
    elif not _DXAPP_OPEN_LINE.fullmatch(raw_lines[opens[0]]):
        shape = (f"line {opens[0] + 1} reads '{raw_lines[opens[0]].strip()}'; the rewrite "
                 f"needs the line to be exactly 'namespace dxapp {{'")
    if shape:
        refusals.append(f"{rel}: {shape}; scope it by hand")
        return text, refusals, problems, [], False, False
    o, c = opens[0], closes[0]
    ns_opens = [(i, m.group(1)) for i, l in enumerate(raw_lines)
                for m in [_ANY_VARIANT_NS_OPEN.fullmatch(l)] if m]
    foreign = sorted({n for _, n in ns_opens if n != ns})
    if foreign:
        refusals.append(f"{rel}: opens namespace {', '.join(foreign)}, but this "
                        f"variant's namespace is {ns}")
        return text, refusals, problems, [], False, False

    new = text
    scoped = False
    if not ns_opens:
        problems.append(f"{rel}: not scoped in namespace dxapp::{ns}")
        lines = list(raw_lines)
        lines.insert(c, f"}}  // namespace {ns}")
        lines.insert(o + 1, f"namespace {ns} {{")
        new = "\n".join(lines)
        scoped = True
    else:
        ns_close = [i for i, l in enumerate(raw_lines) if l == f"}}  // namespace {ns}"]
        if len(ns_opens) != 1 or len(ns_close) != 1 \
                or not o < ns_opens[0][0] < ns_close[0] < c:
            problems.append(f"{rel}: needs exactly one 'namespace {ns} {{' line and one "
                            f"'}}  // namespace {ns}' line, inside namespace dxapp")
        else:
            inside = range(ns_opens[0][0], ns_close[0] + 1)
            continued = False
            for i, l in enumerate(code_lines):
                s = l.strip()
                was_continued, continued = continued, s.endswith("\\")
                if i in inside or i in (o, c) or not s or was_continued \
                        or s.startswith("#"):
                    continue
                problems.append(f"{rel}:{i + 1}: code outside namespace {ns} "
                                f"(first: `{raw_lines[i].strip()}`); move it inside")
                break

    guard_renamed = False
    if guard is not None:
        m = _GUARD.search(new)
        if m is None:
            refusals.append(f"{rel}: carried helper header has no #ifndef/#define guard")
        elif m.group(1) != guard:
            problems.append(f"{rel}: include guard {m.group(1)} is not per-variant "
                            f"({guard})")
            old = m.group(1)
            new = "\n".join(re.sub(rf"\b{old}\b", guard, l) if l.startswith("#") else l
                            for l in new.split("\n"))
            guard_renamed = True

    new, _ = _comment_unused_params(new)
    _, commented = _comment_unused_params(text)
    return new, refusals, problems, commented, scoped, guard_renamed


def _analyse_variant_scope(root: Path) -> dict:
    """The whole mode as data: planned writes, refusals, problems, counts."""
    res = {"writes": {}, "refusals": [], "ns_problems": [], "param_problems": [],
           "variants": 0, "scoped": 0, "guards": 0, "entries": 0, "params": 0,
           "param_headers": 0}
    variants = _variant_dirs(root)
    res["variants"] = len(variants)
    by_ns: dict[str, list[str]] = collections.defaultdict(list)
    for variant, _ in variants:
        by_ns[variant_namespace(variant)].append(variant)
    for ns, vs in sorted(by_ns.items()):
        if len(vs) > 1:
            res["refusals"].append(f"variants {', '.join(sorted(vs))} all map to "
                                   f"namespace {ns}; rename one")
    for variant, vdir in variants:
        ns = variant_namespace(variant)
        factory_name = f"{variant}_factory.hpp"
        for h in sorted((vdir / "factory").glob("*.hpp")):
            rel = h.relative_to(root).as_posix()
            text = _read(h)
            helper_guard = None if h.name == factory_name else (
                f"{variant_guard(variant)}_{re.sub(r'[^0-9A-Za-z]', '_', h.stem).upper()}_HPP")
            new, refusals, problems, commented, scoped, renamed = _scope_header(
                text, ns, helper_guard, rel)
            res["refusals"] += refusals
            res["ns_problems"] += problems
            res["param_problems"] += [
                f"{rel}: {meth}(): parameter '{p}' is never used; write /*{p}*/"
                for meth, p in commented]
            if new != text:
                res["writes"][h] = new
            res["scoped"] += scoped
            res["guards"] += renamed
            res["params"] += len(commented)
            res["param_headers"] += bool(commented)
        classes = _FACTORY_CLASS.findall(_code_only(_read(vdir / "factory" / factory_name)))
        if len(classes) != 1:
            res["refusals"].append(f"{(vdir / 'factory' / factory_name).relative_to(root)}"
                                   f": expected one *Factory class, found {classes}")
            continue
        cls = classes[0]
        for kind in ("sync", "async"):
            e = vdir / f"{variant}_{kind}.cpp"
            if not e.is_file():
                continue
            rel = e.relative_to(root).as_posix()
            text = _read(e)
            wrong = sorted(set(re.findall(rf"\bdxapp::(v_\w+)::{cls}\b", text)) - {ns})
            if wrong:
                res["refusals"].append(f"{rel}: names {cls} in namespace "
                                       f"{', '.join(wrong)}, not {ns}")
                continue
            new = re.sub(rf"\bdxapp::{cls}\b", f"dxapp::{ns}::{cls}", text)
            if new != text:
                res["ns_problems"].append(f"{rel}: names dxapp::{cls}, not "
                                          f"dxapp::{ns}::{cls}")
                res["writes"][e] = new
                res["entries"] += 1
    # Every other factory header, at any depth, is one this mode cannot place: a copied
    # variant dir that kept its old header, a family-level factory/, a deeper tree. It
    # would be linked unscoped, so it is a problem rather than silently skipped.
    placed = {vdir / "factory" for _, vdir in variants}
    for h in sorted(root.rglob("*.hpp")):
        rel_parts = h.relative_to(root).parts
        if h.parent.name != "factory" or rel_parts[0] == "common" or h.parent in placed:
            continue
        res["ns_problems"].append(
            f"{h.relative_to(root).as_posix()}: factory header outside a variant dir "
            f"(<task>/<family>/<variant>/factory/<variant>_factory.hpp), so it cannot be "
            f"scoped; move or rename it")
    return res


def namespace_problems(root: Path) -> list[str]:
    """Everything that leaves a variant's C++ outside its own ``dxapp::v_<variant>``.

    Headers not scoped, code outside the scope, carried helper guards shared between
    variants, entry points naming the unscoped class, and shapes the rewrite refuses.
    Empty means two variants can never collide at link time.
    """
    res = _analyse_variant_scope(Path(root))
    return res["refusals"] + res["ns_problems"]


def parameter_problems(root: Path) -> list[str]:
    """create*() parameters their body never uses, not yet written as ``/*name*/``."""
    return _analyse_variant_scope(Path(root))["param_problems"]


def variant_scope(root: Path, check: bool) -> int:
    root = Path(root)
    fix = VARIANT_SCOPE_FIX.format(root=root)
    if not (root / "common").is_dir():
        print(f"ABORT: {root} has no common/. --variant-scope rewrites the per-variant "
              "tree in place and is meant for src/cpp_example.")
        return 2
    res = _analyse_variant_scope(root)
    if res["refusals"]:
        print(f"ABORT: --variant-scope refuses {root} (nothing was written):")
        for r in res["refusals"]:
            print(f"  {r}")
        return 2
    if check:
        ns_p, par_p = res["ns_problems"], res["param_problems"]
        if not ns_p and not par_p:
            print(f"variant-scope --check {root}: OK ({res['variants']} variants)")
            return 0
        if ns_p:
            print(f"namespace problems ({len(ns_p)}):")
            for p in ns_p:
                print(f"  {p}")
        if par_p:
            print(f"parameter problems ({len(par_p)}):")
            for p in par_p:
                print(f"  {p}")
        print(f"fix: {fix}  (code outside a variant namespace must be moved by hand)")
        return 1
    for path, text in res["writes"].items():
        path.write_bytes(text.encode("utf-8"))
    print(f"variant-scope {root}: {res['variants']} variants, "
          f"{len(res['writes'])} changed")
    print(f"  headers scoped         : {res['scoped']}")
    print(f"  helper guards renamed  : {res['guards']}")
    print(f"  entry points qualified : {res['entries']}")
    print(f"  parameters commented   : {res['params']} in {res['param_headers']} headers")
    left = namespace_problems(root) + parameter_problems(root)
    if left:
        print(f"still wrong after the rewrite ({len(left)}):")
        for p in left:
            print(f"  {p}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant-scope", metavar="ROOT", required=True,
                    help="Scope each variant's generated C++ headers in dxapp::v_<variant> "
                         "so that any number of variants link into one program; comment "
                         "create*() parameters their bodies do not use. ROOT is "
                         "src/cpp_example; the per-variant tree is rewritten in place and "
                         "a second run changes nothing.")
    ap.add_argument("--check", action="store_true",
                    help="write nothing, list what is not scoped and exit 1 if anything is")
    a = ap.parse_args(argv)
    return variant_scope(Path(a.variant_scope), a.check)


if __name__ == "__main__":
    sys.exit(main())
