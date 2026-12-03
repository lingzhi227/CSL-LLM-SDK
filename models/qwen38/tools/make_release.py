"""Assemble a researcher release on ALCF: code, prebuilt artifact, plan, venv, model link, README, permissions.

    export QWEN38_ALCF="ssh cer-usn-01"        # how to run a command on the ALCF user node (default shown)
    export QWEN38_RELEASE_BASE=/projects/<your-project>/qwen38/release   # or --base: required
    export QWEN38_MODEL=/projects/<your-project>/qwen38/model            # or --model: required for build
    python3 models/qwen38/tools/make_release.py build rc3 --commit HEAD --plan PLAN.json --artifact cs_XXXX.tar.gz \
        --venv-from /path/to/your/sdk-2.10-venv        # copied once, shared by all releases
        [--prepare "sh tools/build_rc3.sh"]     # the host inputs: see "host inputs" below
    python3 models/qwen38/tools/make_release.py code rc3 --commit HEAD      # replace only code/ (host-side fixes)
    python3 models/qwen38/tools/make_release.py check rc3                   # permissions + a clean-environment stub run

The code is `git archive` of --commit, taken from the checkout --repo (this repository by default; only framework/ and models/qwen38/ are packed), on
--pack-host if given (over ssh), else here. Everything else runs on the ALCF user node through $QWEN38_ALCF; --plan
and --artifact are paths there (the run that compiled the artifact). The release directory,
<base>/<name>/ (--base or QWEN38_RELEASE_BASE: a directory of yours on ALCF):

    README.md            docs/running-on-alcf.md of the commit (install, run, the API, limits)
    bin/qwen38           the launcher (serve/bin/qwen38): start / status / chat / stop / tunnel / key / stub
    client.py, cs3-tunnel  serve/client.py and framework/serve/cs3-tunnel, to copy to a laptop
    mac/                 qwen38-start / qwen38-chat / qwen38-stop for a Mac with an ALCF session (serve/mac)
    code/                framework/ and models/qwen38/ of --commit (the artifact must have been built from it)
    build/plan.json      the program's plan (gen/wafer.py output; the host reads its geometry)
    build/cs_*.tar.gz    the compiled program: no compile needed (a full-wafer compile takes 1.5 to 2.5 h)
    build/MANIFEST.json  commit, sha256 of plan and artifact (and of the host inputs), their source run, compile key
    build/PREPARE        --prepare's command, run in code/ after every code install (build/prepare.log)

Host inputs. A plan can name files the host reads beside it: wafer.embed.spec (the embedding plan's spec) and
wafer.mtp.build/plan.json (the MTP region's plan), as paths in the code tree. They are not in a commit's tree (they
are generated), so a release gets them one of two ways:
  * --prepare CMD (the intended one): CMD regenerates them in code/ from the checkout (the curated tree's
    `sh tools/build_rc3.sh`), in an empty environment; `code` reruns it after every code install;
  * --host-input PATH (a fallback): copied from the run tree --host-input-from into <rel>/host-inputs/PATH, and
    code/ links each top-level entry (code/debug -> ../host-inputs/debug).
Either way they are checked against the run that loaded the artifact (--host-input-ref, default the artifact's run
directory): MANIFEST.json records the expected digests (host_inputs_expected) and the release's (host_inputs). The
MTP plan must be byte-identical; the embedding spec is compared as canonical JSON without its one provenance field
build.region_plan (the path of the region plan it was made from). `build`, `code` and `check` all verify them.
    venv -> ../venv-sdk-2.10.0   the SDK 2.10 client venv (cerebras_sdk / cerebras_appliance 2.10.0, numpy)
    model -> the checkpoint (Qwen3.8-27B-FP8 safetensors, tokenizer.json, chat_template.jinja)
    results/             acceptance runs, the demo transcript, gate results

Everything is made group-readable (with --group or QWEN38_GROUP, also given to that Unix group, e.g. your
project's), so the members of that group can run it, and nothing points into a home directory. `check` verifies that, and that no code reads outside the release:

  * permissions: every file group-readable, every directory group-searchable (release, venv, model);
  * static: the runtime code (serve/, host/, gen/, ref/) has no sibling-checkout paths (`parents[2]`), `../`
    reads, home-directory or absolute paths, except an explicit allow-list (STATIC_ALLOW: CSL source paths in
    generated layouts, user-given paths, generator-CLI defaults);
  * dynamic: tests/dry_load.py from a copy of code/ and build/ in a scratch directory (with only the model and
    the venv linked in), an empty environment and a scratch HOME. Any hidden dependency fails there instead of on
    a CS-3. It packs the whole load (a few minutes, ~15 GB); --no-dry-load skips it;
  * the stub server through bin/qwen38 with an empty environment and a scratch HOME.
"""
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # the repository
TREE = ("framework", "models/__init__.py", "models/qwen38", "LICENSE")     # what a release's code/ holds
SUB = "models/qwen38"                                # this model's tree in it
ALCF = shlex.split(os.environ.get("QWEN38_ALCF", "ssh cer-usn-01"))
BASE = os.environ.get("QWEN38_RELEASE_BASE", "")     # required: --base or this
MODEL = os.environ.get("QWEN38_MODEL", "")            # required for build: --model or this
GROUP = os.environ.get("QWEN38_GROUP", "")            # optional: the Unix group the release is given to
VENV_NAME = "venv-sdk-2.10.0"


def remote(cmd, data=None, timeout=900):
    r = subprocess.run(ALCF + [cmd], input=data, capture_output=True, timeout=timeout)
    sys.stderr.write(r.stderr.decode()[-3000:])
    if r.returncode != 0:
        raise SystemExit(f"remote failed ({r.returncode}):\n{r.stdout.decode()[-3000:]}")
    return r.stdout.decode()


def pack(commit, repo, pack_host=None):
    """(full sha, tar of TREE at the commit) from the git checkout `repo`, on `pack_host` over ssh if given."""
    def git(cmd, text=True):
        line = f"cd {shlex.quote(repo)} && git {cmd}"
        argv = ["ssh", pack_host, line] if pack_host else ["sh", "-c", line]
        return subprocess.run(argv, capture_output=True, text=text, check=True).stdout
    sha = git(f"rev-parse {shlex.quote(commit)}").strip()
    keep = " ".join(shlex.quote(p) for p in TREE)
    return sha, git(f"archive --format=tar {sha} {keep}", text=False)


INSTALL_CODE = r'''set -eu
REL={rel}
rm -rf "$REL/code.new" && mkdir -p "$REL/code.new"
tar -xf - -C "$REL/code.new"
echo "{sha}" > "$REL/code.new/COMMIT"
rm -rf "$REL/code.old"; [ -d "$REL/code" ] && mv "$REL/code" "$REL/code.old"
mv "$REL/code.new" "$REL/code"; rm -rf "$REL/code.old"
mkdir -p "$REL/bin"
install -m 0750 "$REL/code/models/qwen38/serve/bin/qwen38" "$REL/bin/qwen38"
install -m 0640 "$REL/code/models/qwen38/serve/client.py" "$REL/client.py"
install -m 0750 "$REL/code/framework/serve/cs3-tunnel" "$REL/cs3-tunnel"
mkdir -p "$REL/mac"
for f in "$REL"/code/models/qwen38/serve/mac/* "$REL/code/framework/serve/cs3-tunnel"; do install -m 0750 "$f" "$REL/mac/"; done
chmod 0640 "$REL/mac/qwen38-env.sh" "$REL/mac/qwen38_mac.py"
install -m 0640 "$REL/code/models/qwen38/docs/running-on-alcf.md" "$REL/README.md"
{link_host_inputs}
if [ -f "$REL/build/MANIFEST.json" ]; then        # the manifest names the code now in the release
  /usr/bin/python3 -c 'import json,sys; p=sys.argv[1]; m=json.load(open(p)); m["commit"]=sys.argv[2]; json.dump(m,open(p,"w"),indent=1)' \
    "$REL/build/MANIFEST.json" "{sha}"
fi
echo "code $(cat $REL/code/COMMIT) installed: $(du -sh $REL/code | cut -f1)"
'''

# code/ sees the host inputs at their paths in the tree: a link per top-level entry of host-inputs/ (after every
# code install, and after the inputs are copied)
LINK_HOST_INPUTS = r'''if [ -d "$REL/host-inputs" ]; then
  for e in "$REL"/host-inputs/*; do
    [ -e "$e" ] || continue
    n=$(basename "$e")
    M=$REL/code/models/qwen38
    if [ -e "$M/$n" ] && [ ! -L "$M/$n" ]; then echo "$n is in the commit: not linked"; exit 1; fi
    ln -sfn "../../../host-inputs/$n" "$M/$n"
  done
fi'''

INSTALL_BUILD = r'''set -eu
REL={rel}
mkdir -p "$REL/build" "$REL/results"
cp {plan} "$REL/build/plan.json"
rm -rf "$REL/host-inputs"
for l in "$REL"/code/models/qwen38/*; do   # links into host-inputs/ left by an earlier build (now --prepare)
  if [ -L "$l" ]; then case "$(readlink "$l")" in */host-inputs/*) rm -f "$l" ;; esac; fi
done
for f in {host_inputs}; do                 # paths in the code tree, copied from the run tree that has them
  mkdir -p "$REL/host-inputs/$(dirname "$f")"
  cp "{host_from}/$f" "$REL/host-inputs/$f"
done
{link_host_inputs}
rm -f "$REL/build/PREPARE"
[ -z {prepare} ] || printf '%s\n' {prepare} > "$REL/build/PREPARE"
ART={artifact}
cp "$ART" "$REL/build/"
SRC_RUN=$(dirname "$ART")
if [ ! -x "{venv}/bin/python" ]; then
  [ -n "{venv_src}" ] || {{ echo "no venv at {venv}: give --venv-from (an SDK 2.10 client venv to copy)"; exit 1; }}
  echo "copying the SDK venv to {venv} (once for all releases)"
  cp -a {venv_src} "{venv}.tmp" && mv "{venv}.tmp" "{venv}"
  sed -i "s#^command = .*#command = (a copy of an SDK 2.10 client venv)#" "{venv}/pyvenv.cfg"
fi
ln -sfn ../$(basename {venv}) "$REL/venv"
ln -sfn {model} "$REL/model"
/usr/bin/python3 - "$REL" "$ART" "$SRC_RUN" {sha} <<'EOF'
import datetime, hashlib, json, os, sys
rel, art, src_run, sha = sys.argv[1:]
def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
meta = {{}}
try:
    meta = json.load(open(os.path.join(src_run, "artifact.json")))
except OSError:
    pass
m = dict(release=os.path.basename(rel), commit=sha, created=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
         artifact=dict(file=os.path.basename(art), sha256=digest(os.path.join(rel, "build", os.path.basename(art))),
                       source=art, compile_key=meta.get("key"), flags=meta.get("flags")),
         plan=dict(file="plan.json", sha256=digest(os.path.join(rel, "build", "plan.json")), source={plan!r}),
         model=os.path.realpath(os.path.join(rel, "model")), venv=os.path.realpath(os.path.join(rel, "venv")),
         sdk="Cerebras SDK 2.10 (cerebras_sdk / cerebras_appliance 2.10.0 client)")
hi = os.path.join(rel, "host-inputs")
if os.path.isdir(hi):                     # what the host reads beside the plan (code/ links them)
    m["host_inputs"] = [dict(path=os.path.relpath(os.path.join(d, f), hi), sha256=digest(os.path.join(d, f)),
                             source={host_from!r})
                        for d, _, fs in sorted(os.walk(hi)) for f in sorted(fs)]
json.dump(m, open(os.path.join(rel, "build", "MANIFEST.json"), "w"), indent=1)
print(json.dumps(m, indent=1))
EOF
'''

PREPARE_SH = r'''set -eu
REL={rel}
[ -s "$REL/build/PREPARE" ] || exit 0
CMD=$(cat "$REL/build/PREPARE")
echo "prepare in code/: $CMD (log build/prepare.log)"
T=$(mktemp -d /tmp/qwen38-prepare.XXXXXX)
t0=$(date +%s)
if ! (cd "$REL/code/models/qwen38" && env -i PATH=/usr/bin:/bin HOME="$T" sh -c "$CMD") > "$REL/build/prepare.log" 2>&1; then
  rm -rf "$T"; echo "prepare FAILED; build/prepare.log ends:"; tail -20 "$REL/build/prepare.log"; exit 1
fi
rm -rf "$T"
echo "prepare done in $(( $(date +%s) - t0 )) s"
'''

# The host inputs' digests (module docstring): `expect REL REF` records the reference's in MANIFEST.json,
# `verify REL` compares the release's code/ with them and records them, `check REL` only compares.
HOST_INPUTS_PY = r'''
import hashlib, json, os, sys
mode, rel = sys.argv[1], sys.argv[2]
ref = sys.argv[3] if len(sys.argv) > 3 else ""
w = json.load(open(os.path.join(rel, "build", "plan.json"))).get("wafer") or {}
files = []
if (w.get("embed") or {}).get("spec"):
    files.append((w["embed"]["spec"], "build.region_plan"))
if (w.get("mtp") or {}).get("build"):
    files.append((os.path.join(w["mtp"]["build"], "plan.json"), None))


def digest(path, skip):
    """sha256 of the file; with skip ("a.b"): of its canonical JSON without that one field."""
    if skip is None:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    obj = json.load(open(path))
    *head, last = skip.split(".")
    d = obj
    for k in head:
        d = d.get(k) if isinstance(d, dict) else None
    if isinstance(d, dict):
        d.pop(last, None)
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


mpath = os.path.join(rel, "build", "MANIFEST.json")
m = json.load(open(mpath))
if not files:
    print("  the plan names no host inputs")
    sys.exit(0)
if mode == "expect":
    missing = [p for p, _ in files if not os.path.exists(os.path.join(ref, p))]
    if missing:
        sys.exit(f"the reference run {ref} lacks {missing}: give --host-input-ref (the run that loaded the artifact)")
    m["host_inputs_expected"] = [dict(path=p, digest=digest(os.path.join(ref, p), s), excluding=s, source=ref)
                                 for p, s in files]
    json.dump(m, open(mpath, "w"), indent=1)
    for e in m["host_inputs_expected"]:
        print(f"  expected {e['path']}: {e['digest'][:16]}" + (f" (without {e['excluding']})" if e["excluding"] else ""))
    sys.exit(0)
exp = {e["path"]: e["digest"] for e in m.get("host_inputs_expected", [])}
rows, ok = [], bool(exp)
for p, s in files:
    full = os.path.join(rel, "code/models/qwen38", p)
    got = digest(full, s) if os.path.exists(full) else None
    eq = got is not None and got == exp.get(p)
    ok = ok and eq
    rows.append(dict(path=p, digest=got, excluding=s, equal=eq))
    print(f"  {p}: {'equal' if eq else 'DIFFERENT' if got else 'MISSING'} ({(got or '-')[:16]} / expected "
          f"{(exp.get(p) or '-')[:16]})")
if mode == "verify":
    m["host_inputs"] = rows
    json.dump(m, open(mpath, "w"), indent=1)
print("HOST INPUTS " + ("PASS" if ok else "FAIL" if exp else "FAIL (no expected digests in the manifest)"))
sys.exit(0 if ok else 1)
'''


def host_inputs(mode, rel, ref=""):
    """The host-input verifier on ALCF (HOST_INPUTS_PY)."""
    args = " ".join(shlex.quote(a) for a in (mode, rel, ref) if a)
    return remote(f"/usr/bin/python3 - {args} <<'PYEOF'\n{HOST_INPUTS_PY}\nPYEOF\n", timeout=900).strip()


PERMS = r'''set -eu
REL={rel}
for d in "$REL" {venv}; do
  [ -z {group} ] || chgrp -R {group} "$d" 2>/dev/null || true
  chmod -R g+rX,o-rwx "$d"
  find "$d" -type d -exec chmod g+s {{}} +
done
chmod g+x "$REL/bin/qwen38"
'''

# Lines the static check accepts (grep -E): CSL source paths in generated layouts and their emitters (among them the
# layout's program path prefix '"../../', wherever it appears), a path the user gives (expanduser), the default SDK
# path of the generators' command lines, and gen/collectives.py's link to framework/ in the same code/.
STATIC_ALLOW = (r"set_tile_code|\.csl\"|_csl|prog_dir|'\"\.\./\.\./'|\.lines\(\"\.\.|\.tiles\(\"\.\.|"
                r"expanduser\(\)|Path\.home\(\) / \"\.qwen38\"|add_argument\(\"--sdk\"|# the repository root")
STATIC_PATTERNS = r"parents\[[2-9]\]|[\"'](\.\./)|/home/|Path\.home\(\)|expanduser\(|[\"']/(projects|mnt|Users|tmp)/"

CHECK = r'''set -u
REL={rel}
fail=0
echo "== permissions (group {group})"
for d in "$REL" {venv} $(readlink -f "$REL/model"); do
  n=$(find -L "$d" ! -perm -g+r 2>/dev/null | wc -l); x=$(find -L "$d" -type d ! -perm -g+x 2>/dev/null | wc -l)
  echo "  $d: $n not group-readable, $x dirs not group-searchable"; [ "$n" -eq 0 ] && [ "$x" -eq 0 ] || fail=1
done
p=$REL; while [ "$p" != / ]; do ls -ld "$p" | awk '{{print "  " $1, $3, $4, $9}}'; p=$(dirname "$p"); done
echo "== no paths into a home directory"
if grep -rIl "/home/" "$REL/bin" "$REL/README.md" "$REL/build/MANIFEST.json" "$REL/code/models/qwen38/serve" 2>/dev/null; then fail=1; else echo "  none"; fi
echo "== static: no reads outside the release in the runtime code"
hits=$(cd "$REL/code/models/qwen38" && grep -rn -E {patterns} --include=*.py serve host gen ref | grep -v -E {allow})
if [ -n "$hits" ]; then echo "$hits" | sed 's/^/  /'; fail=1; else echo "  none"; fi
echo "== the venv imports, from an empty environment"
env -i PATH=/usr/bin:/bin HOME=/tmp "$REL/venv/bin/python" -c "import cerebras.sdk.client, numpy; print('  cerebras.sdk.client + numpy', numpy.__version__)" || fail=1
echo "== the stub server through bin/qwen38, scratch HOME, empty environment"
T=$(mktemp -d /tmp/qwen38-check.XXXXXX)
PORT=$((30000 + $$ % 5000))
env -i PATH=/usr/bin:/bin HOME=$T QWEN38_PORT=$PORT sh "$REL/bin/qwen38" stub --idle-release 5m || fail=1
for i in $(seq 1 30); do grep -q "ready in" "$T/.qwen38/server.log" 2>/dev/null && break; sleep 1; done
printf 'Hello from a clean environment.\nSecond turn.\n' > $T/turns.txt
env -i PATH=/usr/bin:/bin HOME=$T QWEN38_PORT=$PORT sh "$REL/bin/qwen38" chat --script $T/turns.txt --no-color || fail=1
env -i PATH=/usr/bin:/bin HOME=$T QWEN38_PORT=$PORT sh "$REL/bin/qwen38" status || fail=1
env -i PATH=/usr/bin:/bin HOME=$T QWEN38_PORT=$PORT sh "$REL/bin/qwen38" stop || fail=1
rm -rf "$T"
if [ {dry} = 1 ]; then
  echo "== dynamic: the dry load from a scratch copy (only the model and the venv linked in)"
  C=$(mktemp -d /tmp/qwen38-dry.XXXXXX)
  cp -r "$REL/code" "$REL/build" "$C/" && {{ [ ! -d "$REL/host-inputs" ] || cp -r "$REL/host-inputs" "$C/"; }} \
    && ln -s "$(readlink -f "$REL/model")" "$C/model" \
    && ln -s "$(readlink -f "$REL/venv")" "$C/venv" && mkdir "$C/home"
  (cd "$C" && env -i PATH=/usr/bin:/bin HOME="$C/home" nice -n 10 timeout -k 30 1800 "$C/venv/bin/python" \
     "$C/code/models/qwen38/tests/dry_load.py" --plan "$C/build/plan.json" --model "$C/model" > "$C/dry.log" 2>&1)
  if grep -q "DRY LOAD PASS" "$C/dry.log"; then grep -E "pack_s|total_GB|reset" "$C/dry.log" | sed 's/^/  /'
  else tail -15 "$C/dry.log" | sed 's/^/  /'; fail=1; fi
  rm -rf "$C"
fi
echo "== manifest"; cat "$REL/build/MANIFEST.json" 2>/dev/null | head -30
[ $fail -eq 0 ] && echo "CHECK PASS" || echo "CHECK FAIL"
'''


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="code + artifact + plan + venv + model link + permissions")
    b.add_argument("name")
    b.add_argument("--commit", required=True)
    b.add_argument("--plan", required=True, help="plan.json on ALCF (from the run that built the artifact)")
    b.add_argument("--artifact", required=True, help="cs_*.tar.gz on ALCF")
    b.add_argument("--model", default=MODEL, help="the checkpoint on ALCF (default: $QWEN38_MODEL)")
    b.add_argument("--venv-from", default="", help="an SDK 2.10 client venv to copy, if <base>/" + VENV_NAME +
                   " does not exist yet")
    b.add_argument("--prepare", default="", help="a command run in code/ after every code install that "
                                                  "regenerates the plan's host inputs (e.g. 'sh tools/build_rc3.sh')")
    b.add_argument("--host-input", action="append", default=[],
                   help="fallback to --prepare: a host input copied from --host-input-from, as a path in the code "
                        "tree; repeatable")
    b.add_argument("--host-input-from", help="the run tree on ALCF that has the --host-input files (default: the "
                                             "artifact's run directory)")
    b.add_argument("--host-input-ref", help="the run on ALCF whose host inputs the release's must equal (default: "
                                            "the artifact's run directory)")
    c = sub.add_parser("code", help="replace code/, bin/, client.py and README.md only")
    c.add_argument("name")
    c.add_argument("--commit", required=True)
    k = sub.add_parser("check", help="permissions, no outside reads (static + dry load), a clean-environment stub run")
    k.add_argument("name")
    k.add_argument("--no-dry-load", action="store_true", help="skip the dry load (it takes a few minutes)")
    for s in (b, c):
        s.add_argument("--repo", default=str(ROOT), help="the git checkout to pack (default: this file's tree)")
        s.add_argument("--pack-host", help="run git on this host over ssh (where --repo is)")
    for s in (b, c, k):
        s.add_argument("--base", default=BASE, help="the releases' parent directory on ALCF (default: "
                       "$QWEN38_RELEASE_BASE)")
        s.add_argument("--group", default=GROUP, help="the Unix group that may read the release (default: "
                       "$QWEN38_GROUP; none: the files' own group)")
    a = p.parse_args()
    if not a.base:
        p.error("set --base or QWEN38_RELEASE_BASE: a directory of yours on ALCF for the releases, e.g. "
                "/projects/<your-project>/qwen38/release")
    if a.cmd == "build" and not a.model:
        p.error("set --model or QWEN38_MODEL: the checkpoint directory on ALCF (Qwen/Qwen3.8-27B-FP8, revision "
                "017b9c7a; docs/running-on-alcf.md, section 1)")
    rel, venv = f"{a.base}/{a.name}", f"{a.base}/{VENV_NAME}"
    q = shlex.quote
    if a.cmd in ("build", "code"):
        sha, tar = pack(a.commit, a.repo, a.pack_host)
        if a.cmd == "build":
            remote(f"mkdir -p {q(rel)}")
        print(remote(INSTALL_CODE.format(rel=q(rel), sha=sha, link_host_inputs=LINK_HOST_INPUTS), tar).strip())
        if a.cmd == "build":
            for h in a.host_input:
                if h.startswith("/") or ".." in Path(h).parts:
                    raise SystemExit(f"--host-input {h}: give a path inside the code tree")
            if a.host_input and a.prepare:
                raise SystemExit("--prepare and --host-input are alternatives")
            host_from = a.host_input_from or os.path.dirname(a.artifact)
            print(remote(INSTALL_BUILD.format(rel=q(rel), plan=q(a.plan), artifact=q(a.artifact), venv=venv,
                                              venv_src=q(a.venv_from) if a.venv_from else "", model=q(a.model),
                                              sha=sha, host_inputs=" ".join(q(h) for h in a.host_input),
                                              host_from=host_from, link_host_inputs=LINK_HOST_INPUTS,
                                              prepare=q(a.prepare)), timeout=1800).strip())
            print(host_inputs("expect", rel, a.host_input_ref or os.path.dirname(a.artifact)))
        print(remote(PREPARE_SH.format(rel=q(rel)), timeout=5400).strip())
        print(host_inputs("verify", rel))
        remote(PERMS.format(rel=q(rel), venv=venv, group=q(a.group)))
        print(f"release {a.name}: {rel} (commit {sha[:12]})")
    else:
        print("== host inputs (build/MANIFEST.json host_inputs_expected)")
        try:
            print(host_inputs("check", rel))
        except SystemExit as exc:
            print(exc)
        print(remote(CHECK.format(rel=q(rel), venv=venv, group=a.group, patterns=q(STATIC_PATTERNS),
                                  allow=q(STATIC_ALLOW), dry=0 if a.no_dry_load else 1), timeout=2400).strip())


if __name__ == "__main__":
    main()
