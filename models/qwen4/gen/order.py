"""Programs before routes: the compiler refuses a route (@set_color_config) of a PE whose program (@set_tile_code) comes
later in the layout. When several generators share PEs (a hand-off crosses a pool, a lane crosses a region),
`tiles_first` rewrites the layout block in two passes: every loop with its program statements only, then every loop
with its route statements only (local consts in both). The PEs, programs and routes are the same;
tests/check_layout.py executes the result."""
import re

STMT = re.compile(r"//[^\n]*|for \(|const \w+ = [^;]+;|@(set_tile_code|set_color_config|export_name|set_rectangle)(?=\()|\}")


def _close(s, i):
    """s[i] is '(': index behind the matching ')'"""
    d, q = 0, False
    for k in range(i, len(s)):
        c = s[k]
        if c == '"': q = not q
        elif q: continue
        elif c in "([{": d += 1
        elif c in ")]}":
            d -= 1
            if d == 0: return k + 1
    raise ValueError("unbalanced")


def parse(s, i):
    """nodes of a block from s[i] to its closing brace: ("for", head, nodes) | ("const", text) | (kind, text); returns
    (nodes, index behind the brace)"""
    out = []
    while True:
        m = STMT.search(s, i)
        assert m, "no closing brace"
        assert not s[i:m.start()].strip(" \n;"), f"not understood: {s[i:m.start()][:80]!r}"
        i = m.end()
        t = m[0]
        if t.startswith("//"): continue
        if t == "}": return out, i
        if t == "for (":
            j = _close(s, i - 1)
            v = re.compile(r"\s*\|(\w+)\| \{").match(s, j)
            body, i = parse(s, v.end())
            out.append(("for", s[m.start():v.end()], body))
        elif t.startswith("const"): out.append(("const", t))
        else:
            j = _close(s, i)
            j = s.index(";", j) + 1
            out.append((m[1], s[m.start():j]))
            i = j


def emit(nodes, keep, ind="  "):
    o = []
    for n in nodes:
        if n[0] == "for":
            body = emit(n[2], keep, ind + "  ")
            if any(not l.lstrip().startswith("const ") for l in body): o += [ind + n[1]] + body + [ind + "}"]
        elif n[0] == "const": o.append(ind + n[1])
        elif n[0] in keep: o.append(ind + n[1])
    return o


def tiles_first(text):
    i = text.index("layout {")
    nodes, j = parse(text, i + len("layout {"))
    return "\n".join([text[:i] + "layout {", *emit(nodes, {"set_rectangle"}), *emit(nodes, {"set_tile_code"}),
        *emit(nodes, {"set_color_config"}), *emit(nodes, {"export_name"}), "}"]) + text[j:]
