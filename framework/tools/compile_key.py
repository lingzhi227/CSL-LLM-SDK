#!/usr/bin/env python3
"""What a generated program is, without compiling it.

    python3 framework/tools/compile_key.py models/gptoss20b          # the model's program (models/*/program.json), checked against what is recorded there
    python3 framework/tools/compile_key.py LAYOUT.csl --flags "..."  # any layout (path relative to the repository root)

Two numbers:
    key       exactly as framework/tools/alcf_job.py computes it for its artifact cache (KEY_FN): the SDK's name, the layout's path, the compile flags
              and every .csl file the layout reaches. A tree whose key matches compiles to the same artifact.
    content   the same program wherever its files lie: every .csl file the layout reaches without comments, each import path replaced by the imported
              file's own digest, down from the layout. Two trees with equal content compile the same code. Paths are resolved as cslc does it, against the
              directory of the tile program (not of the importing file); a file that does not exist there is an error.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import alcf_job  # noqa: E402

NS: dict = {}
exec(alcf_job.KEY_FN, NS)                                   # pylint: disable=exec-used


def program(model):
    """models/<name>/program.json: how the model's program is built, its layout, flags and recorded identity."""
    return json.loads((ROOT / model / "program.json").read_text())


def key_of(layout, flags):
    return NS["key"](str(ROOT), layout, flags)


def content_of(layout, root=ROOT):
    root, done, top = os.path.realpath(root), {}, os.path.normpath(layout)

    def digest(f, base):
        """f's digest; `base`: the directory its imports are relative to."""
        if (f, base) not in done:
            text = re.sub(r"//[^\n]*", "", Path(root, f).read_text())

            def target(m):
                g = os.path.normpath(os.path.join(base, m[1]))
                if g.startswith("..") or not os.path.isfile(os.path.join(root, g)):
                    sys.exit(f"{f} names {m[1]}: there is no {g} (cslc resolves the path against {base}/)")
                is_program = f == top and not text.startswith("@import_module", text.rfind("@", 0, m.start()))
                return f'"{digest(g, os.path.dirname(g) if is_program else base)}"'
            lines = re.sub(r'"([^"\n<>]*\.csl)"', target, text).splitlines()
            done[f, base] = hashlib.sha256("\n".join(x.rstrip() for x in lines if x.strip()).encode()).hexdigest()
        return done[f, base]
    return digest(top, os.path.dirname(top))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", help="a model's directory, or a layout relative to the repository root")
    ap.add_argument("--flags", help="the cslc flags (for a layout)")
    ap.add_argument("--files", action="store_true", help="also list the .csl files")
    a = ap.parse_args()
    p = program(a.what) if os.path.isdir(ROOT / a.what) else dict(layout=a.what, flags=a.flags)
    if not p["flags"]:
        ap.error("--flags is needed for a layout")
    if not (ROOT / p["layout"]).is_file():
        sys.exit(f"{p['layout']} does not exist yet: {p.get('build', 'generate it first')}")
    if a.files:
        print("\n".join(NS["closure"](str(ROOT), p["layout"]) or []), file=sys.stderr)
    got, ok = dict(key=key_of(p["layout"], p["flags"]), content=content_of(p["layout"])), True
    for k, v in got.items():
        want = p.get(k)
        ok = ok and want in (None, v)
        print(f"{k:8} {v}" + ("" if want is None else "  as recorded" if want == v else f"  DIFFERS from the recorded {want}"))
    sys.exit(not ok)


if __name__ == "__main__":
    main()
