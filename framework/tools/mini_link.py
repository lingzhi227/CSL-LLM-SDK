#!/usr/bin/env python3
"""Fast link check of a generated layout: one PE per program class, compiled by cslc in seconds.

A PE's SRAM (its ELF's low sections) depends only on its program and the values of its parameters, not on
its routes or position (cslc probe: two PEs with equal params share an ELF; a different route makes another
ELF of the same size; the memcpy column only marks the first and last column). So this tool walks the
layout block as cslc would (loops, if / else chains, local consts, the header's const arrays), collects every
distinct (program, parameter text with the loop variables and array lookups resolved), and writes a layout
that places one PE of each class on a few rows, with the original header (its constants, structs and
functions) and exports. cslc then links it in seconds, and framework/tools/sram_classes.py gives each program's
fullest variant and its stack room: the same numbers as the full link (checked against full links, e.g.
cache_kv's 528 B on the production region).

    python3 framework/tools/mini_link.py debug/prod/layout.csl [--min-stack 512] [--json OUT.json] [--keep]

Before the link, framework/tools/stride_check.py computes every descriptor stride with the classes' values.
Exit status 1 if a program has less than --min-stack bytes of room, a stride does not fit, or the link fails. The layout's own
`param` declarations get --params values from its header comments (`--params=NAME:V`), else 10.
Conditions the walker cannot evaluate (calls of header functions) take every branch: a superset of the
classes, never fewer.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
CSLC = os.environ.get("CSLC", str(Path.home() / "cerebras/sdk/2.10.1/cslc"))
FABRIC = (762, 1172)          # framework/tools/sram_classes.py: the CS-3 fabric
ROW = 700                     # PEs per row of the link layout

IDENT = r"[A-Za-z_]\w*"


# ------------------------------------------------------------------ lexing helpers
def strip_comments(text: str) -> str:
    out, i, n = [], 0, len(text)
    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text[i] == '"':
            j = text.find('"', i + 1)
            out.append(text[i:j + 1]); i = j + 1
        else:
            out.append(text[i]); i += 1
    return "".join(out)


def match(text: str, i: int, open_: str, close: str) -> int:
    """Index after the bracket that closes text[i] (== open_)."""
    depth = 0
    while i < len(text):
        c = text[i]
        if c == '"':
            i = text.find('"', i + 1)
        elif c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError(f"unbalanced {open_}")


def statement_end(text: str, i: int) -> int:
    """Index after the ';' ending the statement at i (brackets and strings skipped)."""
    depth = 0
    while i < len(text):
        c = text[i]
        if c == '"':
            i = text.find('"', i + 1)
        elif c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        elif c == ";" and depth == 0:
            return i + 1
        i += 1
    raise ValueError("statement without ';'")


# ------------------------------------------------------------------ expressions
IF, ELSE = "\x01IF\x01", "\x01ELSE\x01"             # stand for Python's keywords until the end, so that no `if (` is translated twice


def _close(e: str, i: int) -> int:
    """The index after the ')' that closes the '(' just before i."""
    depth = 1
    while depth:
        depth += {"(": 1, ")": -1}.get(e[i], 0)
        i += 1
    return i


def _ifs(e: str) -> str:
    """Every CSL `if (C) A else B` in e, also inside a larger expression, as `((A) if (C) else (B))`. The expression ends where the bracket around
    it closes, at a comma outside brackets, or at the end of e."""
    m = re.search(r"\bif\s*\(", e)
    if not m:
        return e
    j = _close(e, m.end())
    k, depth = j, 0
    while k < len(e) and not (depth == 0 and e[k] in ")]},"):
        depth += _BRACKETS.get(e[k], 0)
        k += 1
    body, depth, inner = e[j:k], 0, 0                 # inner: `if`s of the then-branch whose `else` is still to come
    for p, c in enumerate(body):
        depth += _BRACKETS.get(c, 0)
        if depth or (p and (body[p - 1].isalnum() or body[p - 1] == "_")):
            continue
        if re.match(r"if\s*\(", body[p:]):
            inner += 1
        elif re.match(r"else\b", body[p:]):
            if inner:
                inner -= 1
                continue
            a, b, cond = _ifs(body[:p].strip()), _ifs(body[p + 4:].strip()), _ifs(e[m.end():j - 1])
            return f"{e[:m.start()]}(({a}) {IF} ({cond}) {ELSE} ({b})){_ifs(e[k:])}"
    raise ValueError(f"`if` without `else` in `{e}`")


_BRACKETS = {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}


def to_py(expr: str) -> str:
    """A CSL expression of a layout or a header as Python: casts dropped, booleans, `!`, integer division, `if (C) A else B`."""
    e = _ifs(expr) if "if" in expr else expr
    e = re.sub(r"@as\(\s*\w+\s*,", "(", e)
    e = re.sub(r"\btrue\b", "True", e)
    e = re.sub(r"\bfalse\b", "False", e)
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"(?<![/])/(?![/])", "//", e)
    return e.replace(IF, "if").replace(ELSE, "else")


def evaluate(expr: str, env: dict):
    try:
        return eval(to_py(expr), {"__builtins__": {}}, env)
    except Exception:
        return None


ARRAY = re.compile(r"\[[^\]]*\]\s*\w+\s*\{([^{}]*)\}\s*$", re.S)


def array_of(expr: str, env: dict):
    """The values of an array constant (`[3]u16{ 1, n, 5 }`), or None: something else, or not evaluable."""
    m = ARRAY.match(expr.strip())
    vals = [evaluate(v.strip(), env) for v in m.group(1).split(",") if v.strip()] if m else [None]
    return None if None in vals else vals


def literal(v) -> str:
    return ("true" if v else "false") if isinstance(v, bool) else str(v)


# ------------------------------------------------------------------ layout model
class Header:
    """The text before `layout {`: kept verbatim in the link layout; its scalar consts and const arrays are
    evaluated for the walk."""

    def __init__(self, text: str):
        self.text = text
        self.env: dict = {}
        self.arrays: dict = {}
        flat = strip_comments(text)
        for m in re.finditer(rf"const\s+({IDENT})\s*=\s*(\[\s*\d+\s*\]\s*\w+\s*\{{[^}}]*\}})\s*;", flat):
            vals = array_of(m.group(2), {})
            if vals is not None:
                self.arrays[m.group(1)] = vals
        for m in re.finditer(rf"const\s+({IDENT})\s*:\s*\w+\s*=\s*([^;]+);", flat):
            v = evaluate(m.group(2), self.env)
            if isinstance(v, (int, bool)):
                self.env[m.group(1)] = v
        self.env.update(self.arrays)
        self.params = re.findall(rf"^\s*param\s+({IDENT})\s*:\s*\w+\s*;", text, re.M)
        self.param_values = {p: int(v) for p, v in re.findall(r"--params=(\w+):(-?\d+)", text)}


def parse_block(text: str, i: int, end: int) -> list:
    """Nodes of the layout block text[i:end]: ('for', var, range args, body), ('if', [(cond, body)], else),
    ('const', name, expr), ('tile', statement text)."""
    nodes = []
    while i < end:
        while i < end and text[i] in " \t\r\n;":
            i += 1
        if i >= end:
            break
        if text[i] == "{":                                  # a bare block: its own scope
            e = match(text, i, "{", "}")
            nodes.append(("block", parse_block(text, i + 1, e - 1)))
            i = e
        elif text.startswith("for", i) and re.match(r"for\s*\(", text[i:]):
            p = text.index("(", i)
            q = match(text, p, "(", ")")
            m = re.match(r"\s*@range\(\s*\w+\s*,(.*)\)\s*$", text[p + 1:q - 1], re.S)
            v = re.match(rf"\s*\|\s*({IDENT})\s*\|\s*", text[q:])
            b = q + v.end()
            assert text[b] == "{", text[i:i + 80]
            e = match(text, b, "{", "}")
            nodes.append(("for", v.group(1), m.group(1), parse_block(text, b + 1, e - 1)))
            i = e
        elif text.startswith("if", i) and re.match(r"if\s*\(", text[i:]):
            branches, other = [], None
            while True:
                p = text.index("(", i)
                q = match(text, p, "(", ")")
                cond = text[p + 1:q - 1]
                b = text.index("{", q)
                e = match(text, b, "{", "}")
                branches.append((cond, parse_block(text, b + 1, e - 1)))
                m = re.match(r"\s*else\s+if\s*\(", text[e:])
                if m:
                    i = e + text[e:].index("if")
                    continue
                m = re.match(r"\s*else\s*\{", text[e:])
                if m:
                    b = e + m.end() - 1
                    e2 = match(text, b, "{", "}")
                    other = parse_block(text, b + 1, e2 - 1)
                    e = e2
                i = e
                break
            nodes.append(("if", branches, other))
        elif text.startswith("const", i) and re.match(rf"const\s+{IDENT}\s*(:\s*\w+\s*)?=", text[i:]):
            e = statement_end(text, i)
            m = re.match(rf"const\s+({IDENT})\s*(?::\s*\w+\s*)?=\s*(.*);\s*$", text[i:e], re.S)
            nodes.append(("const", m.group(1), m.group(2)))
            i = e
        elif text.startswith("@set_tile_code", i):
            e = statement_end(text, i)
            nodes.append(("tile", text[i:e]))
            i = e
        else:
            i = statement_end(text, i)                      # routes, rectangle, exports, asserts: not needed
    return nodes


_PATS: dict = {}
LOOKUP = re.compile(rf"(?<![.\w])({IDENT})\[\s*([\d][\d\s+*/%()-]*|\([\d\s+*/%()-]*)\]")       # NAME[index without names]


def substitute(text: str, subst: dict, arrays: dict) -> str:
    """The text with names replaced by `subst` and lookups in constant arrays (the lists in `arrays`) by their values."""
    if subst:
        names = tuple(sorted(subst, key=len, reverse=True))
        pat = _PATS.get(names)
        if pat is None:
            pat = _PATS[names] = re.compile(r"(?<![.\w])(" + "|".join(map(re.escape, names)) + r")\b")
        text = pat.sub(lambda m: subst[m.group(1)], text)

    def look(m):
        a, i = arrays.get(m.group(1)), m.group(2)
        k = int(i) if i.isdigit() else evaluate(i, {})
        return literal(a[k]) if isinstance(a, list) and isinstance(k, int) and 0 <= k < len(a) else m.group(0)
    return LOOKUP.sub(look, text) if "[" in text else text


TILE = re.compile(r'@set_tile_code\(\s*(.*?)\s*,\s*(.*?)\s*,\s*"([^"]+)"\s*,\s*(\.\{.*\})\s*\)\s*;\s*$', re.S)


def key_of(params: str) -> str:
    return re.sub(r"get_params\([^()]*(\([^()]*\)[^()]*)*\)", "get_params()", re.sub(r"\s+", " ", params))


def walk(nodes, header: Header, env: dict, subst: dict, out: dict):
    """env: values of the names in scope (numbers, and the constant arrays as lists); subst: the text that replaces them."""
    for nd in nodes:
        kind = nd[0]
        if kind == "for":
            _, var, args, body = nd
            a = [evaluate(substitute(x, subst, env), env) for x in split_args(args)]
            if any(v is None for v in a):
                raise ValueError(f"loop range not evaluable: {args}")
            rng = range(a[0]) if len(a) == 1 else range(*a)
            for v in rng:
                walk(body, header, dict(env, **{var: v}), dict(subst, **{var: str(v)}), out)
        elif kind == "block":
            walk(nd[1], header, env, subst, out)
        elif kind == "if":
            _, branches, other = nd
            taken = False
            for cond, body in branches:
                c = evaluate(substitute(cond, subst, env), env)
                if c is None:                                   # unknown: walk it, and keep looking
                    walk(body, header, env, subst, out)
                elif c:
                    walk(body, header, env, subst, out)
                    taken = True
                    break
            if not taken and other is not None:
                walk(other, header, env, subst, out)
        elif kind == "const":
            _, name, expr = nd
            text = substitute(expr, subst, env)
            v = evaluate(text, env)
            a = array_of(expr, env)
            env = dict(env)
            subst = dict(subst)
            if a is not None:
                env[name] = a
            elif isinstance(v, (int, bool)):
                env[name] = v
                subst[name] = literal(v)
            else:
                subst[name] = text.strip()
        else:
            m = TILE.match(nd[1])
            if not m:
                raise ValueError(f"tile statement not understood: {nd[1][:120]}")
            prog, params = m.group(3), substitute(m.group(4), subst, env)
            out.setdefault((prog, key_of(params)), params)


def split_args(s: str) -> list:
    out, depth, cur = [], 0, []
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            out.append("".join(cur)); cur = []
        else:
            cur.append(c)
    out.append("".join(cur))
    return [x.strip() for x in out if x.strip()]


def classes_fast(layout: Path) -> tuple:
    """classes() with framework/tools/elf_model.py's walker: classes by evaluated parameter values, each parameter text
    evaluated once (a full wafer: minutes instead of most of an hour). Classes whose texts differ but whose values
    are equal are one class, as they are one ELF to cslc."""
    import elf_model as E
    text = layout.read_text()
    head, body = text.split("\nlayout {", 1)
    header = Header(head)
    canon = E.Canon(header)
    header.env.update({k: v for k, v in canon.env.items() if callable(v)})
    flat = strip_comments(body)
    out: dict = {}

    class Tiles(E.Walker):
        def walk(self, nodes, env, subst):
            for nd in nodes:
                if nd[0] == "tile":
                    _, _, _, prog, params, ids = nd
                    if "[" in params or not ids.isdisjoint(subst):
                        params = substitute(params, subst, env)
                    out.setdefault((prog, self.canon.key(params)), params)
                elif nd[0] != "color":
                    super().walk([nd], env, subst)

    Tiles(header, canon).walk(E.parse(flat, 0, flat.rindex("}")), dict(header.env), {})
    return header, out, re.findall(r"@export_name\([^;]*\);", flat)


def classes(layout: Path) -> tuple:
    text = layout.read_text()
    head, body = text.split("\nlayout {", 1)
    header = Header(head)
    flat = strip_comments(body)
    nodes = parse_block(flat, 0, flat.rindex("}"))          # body: the layout block after its "{"
    out: dict = {}
    walk(nodes, header, dict(header.env), {}, out)
    exports = re.findall(r"@export_name\([^;]*\);", flat)
    return header, out, exports


def link_layout(layout: Path, dst: Path, fast: bool = False) -> dict:
    header, cls, exports = (classes_fast if fast else classes)(layout)
    reps = list(cls.items())
    rows = -(-len(reps) // ROW)
    W, H = min(len(reps), ROW) + 2, rows
    head = re.sub(r'(@import_module\("<memcpy/get_params>",\s*\.\{\s*\.width\s*=\s*)[^,]+(,\s*\.height\s*=\s*)[^,}]+',
                  lambda m: f"{m.group(1)}{W}{m.group(2)}{H}", header.text)
    lines = [head.rstrip() + "\n", "layout {", f"  @set_rectangle({W}, {H});"]
    for n, ((prog, _), params) in enumerate(reps):
        x, y = 1 + n % ROW, n // ROW
        p = re.sub(r"(\bget_params\()[^()]*(\([^()]*\)[^()]*)*(\))", lambda m: f"{m.group(1)}{x}{m.group(3)}", params)
        lines.append(f'  @set_tile_code({x}, {y}, "{prog}", {p});')
    filler = [(prog, params) for (prog, _), params in reps if prog.endswith("/idle.csl")]
    fill = filler[0] if filler else (reps[0][0][0], reps[0][1])     # no idle program: repeat a class (same ELF)
    used = {(1 + n % ROW, n // ROW) for n in range(len(reps))}
    for y in range(H):
        for x in range(W):
            if (x, y) not in used:
                p = re.sub(r"(\bget_params\()[^()]*(\([^()]*\)[^()]*)*(\))", lambda m: f"{m.group(1)}{x}{m.group(3)}", fill[1])
                lines.append(f'  @set_tile_code({x}, {y}, "{fill[0]}", {p});')
    lines += ["  " + e for e in exports] + ["}"]
    dst.write_text("\n".join(lines) + "\n")
    return dict(classes=len(reps), width=W, height=H, params={p: header.param_values.get(p, 10) for p in header.params}, found=(header, cls))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("layout")
    ap.add_argument("--min-stack", type=int, default=512)
    ap.add_argument("--json", help="write the per-program classes (framework/tools/sram_classes.py format)")
    ap.add_argument("--keep", action="store_true", help="keep the link layout and its ELFs")
    ap.add_argument("--fast", action="store_true", help="classes by evaluated parameter values (framework/tools/elf_model.py's "
                    "walker; for full wafers)")
    a = ap.parse_args()
    layout = Path(a.layout).resolve()
    dst = layout.with_name(layout.stem + "-link.csl")
    out = layout.with_name(layout.stem + "-link-out")
    info = link_layout(layout, dst, a.fast)
    import stride_check                                             # (imports this module)
    strides_fit = stride_check.report(layout, *info["found"])       # before the minutes of the link: cslc says nothing about a stride that is too long
    shutil.rmtree(out, ignore_errors=True)
    cmd = [CSLC, os.path.relpath(dst, ROOT), "--arch=wse3", f"--fabric-dims={FABRIC[0]},{FABRIC[1]}", "--fabric-offsets=4,1",
           "--memcpy", "--channels=1", "-o", os.path.relpath(out, ROOT)]
    cmd += [f"--params={p}:{v}" for p, v in info["params"].items()]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)       # from the repo root: the SDK container binds it
    if r.returncode != 0:
        print("\n".join((r.stdout + r.stderr).splitlines()[-15:]))
        print(f"FAIL link ({info['classes']} classes)")
        sys.exit(1)
    from sram_classes import classes as elf_classes, SRAM
    cls = elf_classes(out)
    worst = min(SRAM - c["end"] for c in cls.values())
    for prog, c in sorted(cls.items(), key=lambda kv: kv[1]["end"], reverse=True):
        print(f"{prog:28s} {c['variants']:5d} classes  low end {c['end']:6d}  stack {SRAM - c['end']:6d}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(layout=str(layout), classes=info["classes"], programs=cls), indent=1, default=str) + "\n")
    if not a.keep:
        shutil.rmtree(out, ignore_errors=True)
        dst.unlink()
    ok = worst >= a.min_stack and strides_fit
    print(f"{'ok' if ok else 'FAIL'}: {info['classes']} classes, least stack room {worst} B (floor {a.min_stack})" + ("" if strides_fit else "; strides that do not fit, see above"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
