#!/usr/bin/env python3
"""Strides of memory descriptors that do not fit, with the values that the programs of a layout really have.

    python3 framework/tools/stride_check.py LAYOUT        (framework/tools/mini_link.py does the same before it links)

`@get_dsd(mem1d_dsd, .{ .base_address = .., .stride = S })` keeps 9 bits of S. Above 255 and below -256 cslc 2.10.1 says nothing and the PE goes to other places: 300 becomes
-212, 562 becomes 50, in the simulator as well. A test with a small page does not show it, because S often comes from the size of the page.

So every program of the layout is taken with every set of its parameter values, and every `.stride` in it and in the modules it imports is computed, with the parameters that
they get from it. What depends on a run-time value is reported, too: give the function an i8 argument instead, which cannot hold more. One form is understood: a function
`fn f(..) u16 { return if (X < Y) X else Y; }` with a constant Y is at most Y, and Y is what is checked. `tensor_access` needs no check (cslc
refuses more than 127), nor does mem4d_dsd (right up to 511, measured in the simulator). Exit status 1 if a stride does not fit or could not be computed.
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elf_model import Canon                                                                                # noqa: E402
from mini_link import IDENT, classes_fast, match, split_args, statement_end, strip_comments, to_py         # noqa: E402

LEAST, MOST = -256, 255
DEFINITION = re.compile(rf"(?:export\s+)?(?:param|const)\s+({IDENT})\s*(?::[^=;]*)?=(.*);$", re.S)
IMPORT = re.compile(r"@import_module\((.*)\)$", re.S)
BLOCK = re.compile(r"(?:(?:export|inline|noinline)\s+)*(?:fn|task|comptime)\b")
SMALLER = re.compile(rf"(?:inline\s+)?fn\s+({IDENT})\s*\(([^)]*)\)\s*u\d+\s*\{{\s*return\s+if\s*\(([^<>=]+)<([^<>=]+)\)(.+?)\belse\b(.+?);\s*\}}$", re.S)      # the smaller of two numbers, >= 0


class File:
    """A .csl file. consts: names at file level -> their text; strides: [(line, text, constants of the block before it, names of the block's arguments, those of 8 bits)];
    smaller: function that returns the smaller of two numbers -> (its arguments, the second number)."""

    def __init__(self, path, text):
        self.path, self.consts, self.strides, self.smaller, self.inner_imports = path, {}, [], {}, False
        text, i = strip_comments(text), 0
        while True:
            i += len(re.match(r"[\s;]*", text[i:])[0])
            if i >= len(text):
                return
            head = i                                                       # the end of a block's head: name and arguments
            if BLOCK.match(text, i):
                head = text.index("{", i)
                end = match(text, head, "{", "}")
                self.inner_imports |= '.csl"' in text[head:end]
                m = SMALLER.match(text[i:end])
                if m and m[3].split() == m[5].split() and m[4].split() == m[6].split():
                    self.smaller[m[1]] = (re.findall(rf"({IDENT})\s*:", m[2]), m[4].strip())
            else:
                end = statement_end(text, i)
                m = DEFINITION.match(text[i:end])
                if m:
                    self.consts[m[1]] = m[2].strip()
            for m in re.finditer(r"\.stride\s*=\s*", text[i:end]):
                p = i + m.end()
                q, depth = p, 0
                while depth or text[q] not in ",}":
                    depth += {"(": 1, ")": -1}.get(text[q], 0)
                    q += 1
                before = re.findall(rf"\bconst\s+({IDENT})\s*(?::[^=;]*)?=([^;]*);", text[head:p]) if head > i else []
                arguments = dict(re.findall(rf"({IDENT})\s*:\s*([^,)]*)", text[i:head]))
                self.strides.append((text.count("\n", 0, p) + 1, text[p:q].strip(), dict(before), arguments))
            i = end


class Struct:
    """`.{ .name = text, .. }`; a field is computed in the scope in which the struct was written, when somebody asks for it."""

    def __init__(self, fields, scope):
        self._fields, self._scope = fields, scope

    def __getattr__(self, name):
        if name not in self._fields:
            raise KeyError(name)
        return value(self._fields[name], self._scope)


class Scope:
    """The names of a file in one program: parameters by the values given, constants computed when somebody asks. In a block (`outer`): its constants and arguments first."""

    def __init__(self, texts, base, given=None, outer=None, unknown=()):
        self._texts, self._base, self._given, self._outer, self._unknown, self._known = texts, base, given, outer, unknown, {}

    def __getitem__(self, name):
        if name in self._known:
            return self._known[name]
        if name in self._unknown:
            raise KeyError(name)
        if self._given is not None and name in self._given._fields:
            v = getattr(self._given, name)
        elif name in self._texts:
            v = value(self._texts[name], self)
        elif self._outer is not None:
            v = self._outer[name]
        else:
            raise KeyError(name)
        self._known[name] = v
        return v

    __getattr__ = __getitem__                                              # a constant of an imported module


FILES = {}


def file_of(path):
    path = path.resolve()
    if path not in FILES:
        FILES[path] = File(path, path.read_text())
    return FILES[path]


def module(path, given, base):
    """The scope of a file with these parameters. Imports are relative to the directory of the tile program (base), as cslc resolves them."""
    f = file_of(path)
    s = Scope(f.consts, base, given)
    s.file = f
    return s


def value(text, scope):
    """What an expression is: a number, a string, a Struct, a module's Scope. An exception if it is not known here."""
    t = text.strip()
    if re.fullmatch(r'"[^"]*"', t):
        return t[1:-1]
    if re.match(r"if\s*\(", t):
        q = match(t, t.index("("), "(", ")")
        a, b = re.match(r"(.+?)\s+else\s+(.+)$", t[q:], re.S).groups()
        return value(a if value(t[t.index("(") + 1:q - 1], scope) else b, scope)
    if t.startswith((".{", "{")):
        fields = (re.match(rf"\.({IDENT})\s*=\s*(.*)$", x, re.S) for x in split_args(t[t.index("{") + 1:t.rindex("}")]))
        return Struct({m[1]: m[2] for m in fields if m}, scope)
    m = IMPORT.match(t)
    if m:                                                                  # (the path may be chosen by `if`)
        path, *given = split_args(m[1])
        path = value(path, scope)
        return Struct({}, scope) if path.startswith("<") else module(scope._base / path, value(given[0] if given else ".{}", scope), scope._base)
    return eval(to_py(t), {"__builtins__": {}}, scope)                     # pylint: disable=eval-used


def at_most(text, scope):
    """The largest value of a call of a function that returns the smaller of a run-time value and a constant. An exception if the text is not one."""
    call = re.match(rf"({IDENT})\s*\(", text)
    if match(text, call.end() - 1, "(", ")") != len(text):
        raise ValueError("more than one call")
    arguments, limit = scope.file.smaller[call[1]]
    return int(value(limit, Scope({}, scope._base, outer=scope, unknown=arguments)))


def look(scope, found, problems, program):
    """All strides of a file and of what it imports: found[(file, line, text)] = values, problems[(file, line, what)] = programs."""
    f = scope.file
    for line, text, before, arguments in f.strides:
        bare = re.sub(r"^@as\(\s*\w+\s*,\s*(.*)\)$", r"\1", text).strip()
        if re.fullmatch(r"[iu]8", arguments.get(bare, "").strip()):
            continue
        try:
            try:
                v = int(value(text, Scope(before, scope._base, outer=scope, unknown=arguments.keys() - before.keys())))
            except Exception:                                              # pylint: disable=broad-except
                v = at_most(bare, scope)
                if re.match(r"@as\(\s*i8\b", text) and v > 127:
                    raise                                                  # (the cast of a run-time value would cut it off)
            found.setdefault((f.path, line, text), set()).add(v)
            if not LEAST <= v <= MOST:
                problems.setdefault((f.path, line, f".stride = {text} is {v}: it does not fit and becomes {(v + 256) % 512 - 256}"), set()).add(program)
        except Exception:                                                  # pylint: disable=broad-except
            problems.setdefault((f.path, line, f".stride = {text} cannot be computed here (a run-time value? then take an i8 argument)"), set()).add(program)
    for name, text in f.consts.items():
        if '.csl"' in text:
            try:
                m = scope[name]
            except Exception as e:                                         # pylint: disable=broad-except
                problems.setdefault((f.path, 0, f"the module {name} could not be followed ({type(e).__name__}: {e})"), set()).add(program)
                continue
            if isinstance(m, Scope):
                look(m, found, problems, program)
    if f.inner_imports:
        problems.setdefault((f.path, 0, "a module imported inside a function or comptime block is not followed"), set()).add(program)


def check(layout, header, classes):
    """({(file, line, text): values}, {(file, line, what): programs}) of a layout; classes: {(program, _): parameter text} (mini_link.classes)."""
    found, problems, canon, seen = {}, {}, Canon(header), set()
    constants = File(layout, header.text).consts                           # a parameter may be one of the header's structs
    for (prog, _), params in classes.items():
        key = canon.key(params)
        if (prog, key) not in seen:
            seen.add((prog, key))
            path = layout.parent / prog
            look(module(path, value(key, Scope(constants, path.parent)), path.parent), found, problems, path.name)
    return found, problems


def report(layout, header, classes):
    """Print the result; True if every stride fits."""
    found, problems = check(layout, header, classes)
    for (path, line, what), programs in sorted(problems.items()):
        print(f"FAIL {path.name}{f':{line}' if line else ''}: {what}   [{', '.join(sorted(programs))}]")
    values = [v for s in found.values() for v in s]
    print(f"strides: {len(found)} descriptors computed" + (f", values {min(values)} to {max(values)}" if values else "") + f"; {len(problems)} problems")
    return not problems


def main():
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    t, layout = time.time(), Path(sys.argv[1]).resolve()
    header, classes, _ = classes_fast(layout)
    ok = report(layout, header, classes)
    print(f"{len(classes)} program classes, {time.time() - t:.0f} s")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
