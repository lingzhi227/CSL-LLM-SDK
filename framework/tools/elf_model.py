#!/usr/bin/env python3
"""ELF model of a generated layout: how many distinct PE images cslc will emit, without compiling.

cslc emits one ELF per distinct (program, parameter values, color configuration of the PE); the memcpy
parameters only differ at the first and last column (docs/kv-pages.md §8 item 5: a probe of 6 PEs; the model
reproduces rfar3-hw-003's 8,688 cache_kv ELFs). The program load on CS-3 grows with that count (~1 min per 1k
ELFs, docs/embedding.md §10.5), so this is the D6 metric (ROADMAP: fewer PE code variants).

The walk is framework/tools/mini_link.py's (loops, if / else chains, local consts, the header's const arrays) with
the color configs kept: every `@set_tile_code` and `@set_color_config` statement is evaluated to its PE, and a
PE's image key is (program, its parameter text with get_params normalized, edge column, the sorted color
configs set on it). Against three compiled wafers (16 channels) the count of the cell programs is exact (3,924, 6,238 and 18,601); the SDK adds
136 programs of its own, and memcpy makes some tens more of the idle PEs and others. A wafer without KV pools had 5 % more cell images than
the model says, for a reason not found. A condition the walker cannot evaluate is counted and reported (it then takes every
branch, as mini_link does, so the count is an upper bound).

    python3 framework/tools/elf_model.py LAYOUT [--json OUT] [--top 20]

Prints the ELF count per program (and which PEs share how many images), and the PEs with color configs
but no tile code (a layout error) if any.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mini_link import (IDENT, Header, array_of, key_of, literal, match, split_args,  # noqa: E402
                       statement_end, strip_comments, substitute, to_py)

TILE = re.compile(r'@set_tile_code\(\s*(.*?)\s*,\s*(.*?)\s*,\s*"([^"]+)"\s*,\s*(\.\{.*\})\s*\)\s*;\s*$', re.S)
COLOR = re.compile(r"@set_color_config\(\s*(.*?)\s*,\s*(.*?)\s*,\s*(.*)\)\s*;\s*$", re.S)


def parse(text: str, i: int, end: int) -> list:
    """Nodes of a layout block: ('for', var, args, body), ('if', [(cond, body)], else), ('const', name, expr),
    ('block', body), ('tile', x, y, prog, params), ('color', x, y, rest)."""
    nodes = []
    while i < end:
        while i < end and text[i] in " \t\r\n;":
            i += 1
        if i >= end:
            break
        if text[i] == "{":
            e = match(text, i, "{", "}")
            nodes.append(("block", parse(text, i + 1, e - 1)))
            i = e
        elif text.startswith("for", i) and re.match(r"for\s*\(", text[i:i + 8]):
            p = text.index("(", i)
            q = match(text, p, "(", ")")
            m = re.match(r"\s*@range\(\s*\w+\s*,(.*)\)\s*$", text[p + 1:q - 1], re.S)
            v = re.match(rf"\s*\|\s*({IDENT})\s*\|\s*", text[q:q + 64])
            b = q + v.end()
            e = match(text, b, "{", "}")
            nodes.append(("for", v.group(1), m.group(1), parse(text, b + 1, e - 1)))
            i = e
        elif text.startswith("if", i) and re.match(r"if\s*\(", text[i:i + 8]):
            branches, other = [], None
            while True:
                p = text.index("(", i)
                q = match(text, p, "(", ")")
                cond = text[p + 1:q - 1]
                b = text.index("{", q)
                e = match(text, b, "{", "}")
                branches.append((cond, parse(text, b + 1, e - 1)))
                m = re.match(r"\s*else\s+if\s*\(", text[e:e + 32])
                if m:
                    i = e + text[e:].index("if")
                    continue
                m = re.match(r"\s*else\s*\{", text[e:e + 32])
                if m:
                    b = e + m.end() - 1
                    e2 = match(text, b, "{", "}")
                    other = parse(text, b + 1, e2 - 1)
                    e = e2
                i = e
                break
            nodes.append(("if", branches, other))
        elif text.startswith("const", i) and re.match(rf"const\s+{IDENT}\s*(:\s*\w+\s*)?=", text[i:i + 96]):
            e = statement_end(text, i)
            m = re.match(rf"const\s+({IDENT})\s*(?::\s*\w+\s*)?=\s*(.*);\s*$", text[i:e], re.S)
            nodes.append(("const", m.group(1), m.group(2)))
            i = e
        elif text.startswith("@set_tile_code", i):
            e = statement_end(text, i)
            m = TILE.match(text[i:e])
            if not m:
                raise ValueError(f"tile statement not understood: {text[i:i + 120]}")
            nodes.append(("tile", m.group(1), m.group(2), m.group(3), m.group(4), idents(m.group(4))))
            i = e
        elif text.startswith("@set_color_config", i):
            e = statement_end(text, i)
            st = text[i:e]
            p = st.index("(")
            args = split_args(st[p + 1:st.rindex(")")])
            rest = re.sub(r"\s+", " ", ", ".join(args[2:]))
            nodes.append(("color", args[0], args[1], rest, idents(rest)))
            i = e
        else:
            i = statement_end(text, i)
    return nodes


def idents(text: str) -> frozenset:
    """Names a statement's text may take from loop variables or local consts (not field names)."""
    return frozenset(re.findall(rf"(?<![.\w])({IDENT})\b", re.sub(r'"[^"]*"', "", text)))


class Walker:
    def __init__(self, header: Header, canon: "Canon"):
        self.h = header
        self.canon = canon
        self.code_cache: dict = {}
        self.tiles: dict = {}               # (x, y) -> (prog, params key)
        self.colors: dict = defaultdict(list)
        self.unknown = 0
        self.texts: dict = {}               # interned texts
        self.retile = 0
        self.early = 0                      # color configs before their PE's tile code (a cslc error)
        self.early_example = None

    def ev(self, expr: str, env: dict):
        c = self.code_cache.get(expr)
        if c is None:
            c = self.code_cache[expr] = compile(to_py(expr), "<expr>", "eval")
        try:
            return eval(c, {"__builtins__": {}}, env)
        except NameError as e:
            raise ValueError(f"cannot evaluate `{expr}` in the layout: {e}") from None

    def intern(self, s: str) -> int:
        k = self.texts.get(s)
        if k is None:
            k = self.texts[s] = len(self.texts)
        return k

    def walk(self, nodes, env: dict, subst: dict):
        for nd in nodes:
            kind = nd[0]
            if kind == "for":
                _, var, args, body = nd
                a = [self.ev(substitute(x, {}, env), env) for x in split_args(args)]
                rng = range(a[0]) if len(a) == 1 else range(*a)
                saved = (env.get(var), subst.get(var))
                for v in rng:
                    env[var] = v
                    subst[var] = str(v)
                    self.walk(body, env, subst)
                for d, old in zip((env, subst), saved):
                    if old is None:
                        d.pop(var, None)
                    else:
                        d[var] = old
            elif kind == "block":
                self.walk(nd[1], dict(env), dict(subst))
            elif kind == "if":
                _, branches, other = nd
                taken = False
                for cond, body in branches:
                    try:
                        c = self.ev(cond, env)
                    except Exception:
                        c = None
                    if c is None:
                        self.unknown += 1
                        self.walk(body, dict(env), dict(subst))
                    elif c:
                        self.walk(body, dict(env), dict(subst))
                        taken = True
                        break
                if not taken and other is not None:
                    self.walk(other, dict(env), dict(subst))
            elif kind == "const":
                _, name, expr = nd
                a = array_of(expr, env)
                try:
                    v = self.ev(expr, env) if a is None else None
                except Exception:
                    v = None
                if a is not None:
                    env[name] = a                                   # looked up by `substitute` and by `ev`
                elif isinstance(v, (int, bool)):
                    env[name] = v
                    subst[name] = literal(v)
                else:
                    subst[name] = substitute(expr, subst, env).strip()
            elif kind == "tile":
                _, xe, ye, prog, params, ids = nd
                x, y = self.ev(xe, env), self.ev(ye, env)
                if "[" in params or not ids.isdisjoint(subst):
                    params = substitute(params, subst, env)
                if (x, y) in self.tiles:
                    self.retile += 1
                self.tiles[(x, y)] = (prog, self.intern(self.canon.key(params)))
            else:
                _, xe, ye, rest, ids = nd
                x, y = self.ev(xe, env), self.ev(ye, env)
                if "[" in rest or not ids.isdisjoint(subst):
                    rest = substitute(rest, subst, env)
                if (x, y) not in self.tiles:            # cslc: "no @set_tile_code called for coordinates"
                    self.early += 1
                    self.early_example = self.early_example or (x, y, rest[:80])
                self.colors[(x, y)].append(self.intern(rest))


class Canon:
    """Parameter values as cslc sees them: a struct literal's fields, each evaluated where it can be (header
    constants, arrays, one-statement functions, `if` expressions, and struct-returning functions of local
    consts + `return .{..}`), so two PEs whose parameter texts differ but whose values are equal share a key."""

    def __init__(self, header: Header):
        self.env = dict(header.env)
        self.fns: dict = {}
        flat = strip_comments(header.text)
        for m in re.finditer(rf"\bfn\s+({IDENT})\s*\(([^)]*)\)\s*[\w\[\]]+\s*\{{", flat):
            e = match(flat, m.end() - 1, "{", "}")
            names = [a.split(":")[0].strip() for a in m.group(2).split(",") if a.strip()]
            body = flat[m.end():e - 1]
            stmts = [st.strip() for st in self._split(body, ";") if st.strip()]
            self.fns[m.group(1)] = (names, stmts)
            if len(stmts) == 1 and stmts[0].startswith("return") and ".{" not in stmts[0]:
                try:
                    self.env[m.group(1)] = eval(f"lambda {', '.join(names)}: {to_py(stmts[0][6:].strip())}",
                                                {"__builtins__": {}, **header.env})
                except SyntaxError:
                    pass
        self.memo: dict = {}

    @staticmethod
    def _split(text: str, sep: str) -> list:
        out, depth, cur, i = [], 0, [], 0
        while i < len(text):
            c = text[i]
            if c == '"':
                j = text.index('"', i + 1)
                cur.append(text[i:j + 1]); i = j + 1
                continue
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            if c == sep and depth == 0:
                out.append("".join(cur)); cur = []
            else:
                cur.append(c)
            i += 1
        out.append("".join(cur))
        return out

    def value(self, text: str, env: dict) -> str:
        t = text.strip()
        if t.startswith(".{"):
            inner = t[2:t.rindex("}")]
            fields = []
            for f in self._split(inner, ","):
                f = f.strip()
                if not f:
                    continue
                m = re.match(rf"\.({IDENT})\s*=\s*(.*)$", f, re.S)
                fields.append(f".{m.group(1)}={self.value(m.group(2), env)}" if m else self.value(f, env))
            return "{" + ",".join(fields) + "}"
        m = re.match(rf"({IDENT})\s*\((.*)\)$", t, re.S)
        if m and m.group(1) in self.fns and m.group(1) not in env:
            names, stmts = self.fns[m.group(1)]
            try:
                args = [eval(compile(to_py(a), "<arg>", "eval"), {"__builtins__": {}}, env)
                        for a in split_args(m.group(2))]
                loc = dict(env, **dict(zip(names, args)))
                for st in stmts:
                    c = re.match(rf"const\s+({IDENT})\s*(?::\s*\w+\s*)?=\s*(.*)$", st, re.S)
                    if c:
                        loc[c.group(1)] = eval(compile(to_py(c.group(2)), "<c>", "eval"), {"__builtins__": {}}, loc)
                    elif st.startswith("return"):
                        return self.value(st[6:], loc)
            except Exception:
                return t
        try:
            v = eval(compile(to_py(t), "<v>", "eval"), {"__builtins__": {}}, env)
            if isinstance(v, (bool, int, float)):
                return literal(v) if not isinstance(v, float) else repr(v)
        except Exception:
            pass
        return re.sub(r"\s+", " ", t)

    def key(self, params: str) -> str:
        k = self.memo.get(params)
        if k is None:
            k = self.memo[params] = self.value(key_of(params), self.env)
        return k


def model(layout: Path) -> dict:
    t0 = time.monotonic()
    text = layout.read_text()
    head, body = text.split("\nlayout {", 1)
    header = Header(head)
    canon = Canon(header)
    header.env.update({k: v for k, v in canon.env.items() if callable(v)})
    flat = strip_comments(body)
    nodes = parse(flat, 0, flat.rindex("}"))
    t1 = time.monotonic()
    w = Walker(header, canon)
    w.walk(nodes, dict(header.env), {})
    t2 = time.monotonic()
    W = max(x for x, _ in w.tiles) + 1
    images: dict = {}
    per_prog: dict = defaultdict(set)
    pes_per_prog: Counter = Counter()
    for (x, y), (prog, pk) in w.tiles.items():
        key = (prog, pk, x == 0 or x == W - 1, tuple(sorted(w.colors.get((x, y), ()))))
        images[key] = images.get(key, 0) + 1
        per_prog[prog].add(key)
        pes_per_prog[prog] += 1
    orphan = [q for q in w.colors if q not in w.tiles]
    progs = {p: dict(elfs=len(k), pes=pes_per_prog[p],
                     param_classes=len({kk[1] for kk in k})) for p, k in per_prog.items()}
    return dict(layout=str(layout), elfs=len(images), pes=len(w.tiles), programs=progs,
                unknown_conditions=w.unknown, retiled=w.retile, orphan_color_pes=len(orphan),
                color_before_tile=w.early, color_before_tile_example=w.early_example,
                color_statements=sum(len(v) for v in w.colors.values()),
                seconds=dict(parse=round(t1 - t0, 1), walk=round(t2 - t1, 1), count=round(time.monotonic() - t2, 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("layout")
    ap.add_argument("--json", help="write the model")
    ap.add_argument("--top", type=int, default=25, help="programs to print, most ELFs first")
    a = ap.parse_args()
    r = model(Path(a.layout).resolve())
    print(f"{r['elfs']:,} ELFs over {r['pes']:,} PEs ({r['color_statements']:,} color configs); "
          f"unknown conditions {r['unknown_conditions']}, re-tiled PEs {r['retiled']}, "
          f"PEs with routes but no code {r['orphan_color_pes']}, color configs before the tile code "
          f"{r['color_before_tile']} {r['color_before_tile_example'] or ''}; {r['seconds']}")
    for p, c in sorted(r["programs"].items(), key=lambda kv: -kv[1]["elfs"])[:a.top]:
        print(f"  {c['elfs']:7,d} ELFs  {c['param_classes']:6,d} param classes  {c['pes']:8,d} PEs  {p}")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
