"""Assemble a researcher release on ALCF: code, prebuilt artifact, plan, venv, model link, README, permissions.

    export QWEN38_ALCF="ssh cer-usn-01"        # how to run a command on the ALCF user node (default shown)
    export QWEN38_RELEASE_BASE=/projects/<your-project>/qwen38/release   # or --base: required
    export QWEN38_MODEL=/projects/<your-project>/qwen38/model            # or --model: required for build
    python3 tools/make_release.py build rc2 --commit HEAD --plan PLAN.json --artifact cs_XXXX.tar.gz \
        --venv-from /path/to/your/sdk-2.10-venv        # copied once, shared by all releases
    python3 tools/make_release.py code rc2 --commit HEAD      # replace only code/ (host-side fixes)
    python3 tools/make_release.py check rc2                   # permissions + a clean-environment stub run

The code is `git archive` of --commit (without local runs/ and debug/), taken from the checkout --repo (this
directory by default, so in a larger repository only this directory is packed), on
--pack-host if given (over ssh), else here. Everything else runs on the ALCF user node through $QWEN38_ALCF; --plan
and --artifact are paths there (the run that compiled the artifact). The release directory,
<base>/<name>/ (--base or QWEN38_RELEASE_BASE: a directory of yours on ALCF):

    README.md            docs/running-on-alcf.md of the commit (install, run, the API, limits)
    bin/qwen38           the launcher (serve/bin/qwen38): start / status / chat / stop / tunnel / key / stub
    client.py, cs3-tunnel  serve/client.py and serve/bin/cs3-tunnel, to copy to a laptop
    mac/                 qwen38-start / qwen38-chat / qwen38-stop for a Mac with an ALCF session (serve/mac)
    code/                the source tree of --commit (the artifact must have been built from it)
    build/plan.json      the program's plan (gen/wafer.py output; the host reads its geometry)
    build/cs_*.tar.gz    the compiled program: no compile needed (a full-wafer compile takes ~2.5 h)
    build/MANIFEST.json  commit, sha256 of plan and artifact, their source run, compile key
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

ROOT = Path(__file__).resolve().parents[1]
ALCF = shlex.split(os.environ.get("QWEN38_ALCF", "ssh cer-usn-01"))
BASE = os.environ.get("QWEN38_RELEASE_BASE", "")     # required: --base or this
MODEL = os.environ.get("QWEN38_MODEL", "")            # required for build: --model or this
GROUP = os.environ.get("QWEN38_GROUP", "")            # optional: the Unix group the release is given to
VENV_NAME = "venv-sdk-2.10.0"
EXCLUDE = ("runs", "debug", "simfab_traces")      # local outputs; the cited CS-3 records are in evidence/


def remote(cmd, data=None, timeout=900):
    r = subprocess.run(ALCF + [cmd], input=data, capture_output=True, timeout=timeout)
    sys.stderr.write(r.stderr.decode()[-3000:])
    if r.returncode != 0:
        raise SystemExit(f"remote failed ({r.returncode}):\n{r.stdout.decode()[-3000:]}")
    return r.stdout.decode()


def pack(commit, repo, pack_host=None):
    """(full sha, tar of the commit's tree without EXCLUDE) from the git checkout `repo`, on `pack_host` over ssh
    if given. git lists and archives relative to `repo`, so a subdirectory of a repository packs only itself."""
    def git(cmd, text=True):
        line = f"cd {shlex.quote(repo)} && git {cmd}"
        argv = ["ssh", pack_host, line] if pack_host else ["sh", "-c", line]
        return subprocess.run(argv, capture_output=True, text=text, check=True).stdout
    sha = git(f"rev-parse {shlex.quote(commit)}").strip()
    keep = [p for p in git(f"ls-tree --name-only {sha}").split() if p not in EXCLUDE and not p.startswith("wio_flows")]
    keep = " ".join(shlex.quote(p) for p in keep)
    return sha, git(f"archive --format=tar {sha} {keep}", text=False)


INSTALL_CODE = r'''set -eu
REL={rel}
rm -rf "$REL/code.new" && mkdir -p "$REL/code.new"
tar -xf - -C "$REL/code.new"
echo "{sha}" > "$REL/code.new/COMMIT"
rm -rf "$REL/code.old"; [ -d "$REL/code" ] && mv "$REL/code" "$REL/code.old"
mv "$REL/code.new" "$REL/code"; rm -rf "$REL/code.old"
mkdir -p "$REL/bin"
install -m 0750 "$REL/code/serve/bin/qwen38" "$REL/bin/qwen38"
install -m 0640 "$REL/code/serve/client.py" "$REL/client.py"
install -m 0750 "$REL/code/serve/bin/cs3-tunnel" "$REL/cs3-tunnel"
mkdir -p "$REL/mac"
for f in "$REL"/code/serve/mac/* "$REL/code/serve/bin/cs3-tunnel"; do install -m 0750 "$f" "$REL/mac/"; done
chmod 0640 "$REL/mac/qwen38-env.sh" "$REL/mac/qwen38_mac.py"
install -m 0640 "$REL/code/docs/running-on-alcf.md" "$REL/README.md"
if [ -f "$REL/build/MANIFEST.json" ]; then        # the manifest names the code now in the release
  /usr/bin/python3 -c 'import json,sys; p=sys.argv[1]; m=json.load(open(p)); m["commit"]=sys.argv[2]; json.dump(m,open(p,"w"),indent=1)' \
    "$REL/build/MANIFEST.json" "{sha}"
fi
echo "code $(cat $REL/code/COMMIT) installed: $(du -sh $REL/code | cut -f1)"
'''

INSTALL_BUILD = r'''set -eu
REL={rel}
mkdir -p "$REL/build" "$REL/results"
cp {plan} "$REL/build/plan.json"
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
json.dump(m, open(os.path.join(rel, "build", "MANIFEST.json"), "w"), indent=1)
print(json.dumps(m, indent=1))
EOF
'''

PERMS = r'''set -eu
REL={rel}
for d in "$REL" {venv}; do
  [ -z {group} ] || chgrp -R {group} "$d" 2>/dev/null || true
  chmod -R g+rX,o-rwx "$d"
  find "$d" -type d -exec chmod g+s {{}} +
done
chmod g+x "$REL/bin/qwen38"
'''

# Lines the static check accepts (grep -E): CSL source paths in generated layouts and their emitters, a path the
# user gives (expanduser), the default SDK path of the generators' command lines.
STATIC_ALLOW = (r"set_tile_code|\.csl\"|_csl|prog_dir|replace\('\"\.\./\.\./'|\.lines\(\"\.\.|\.tiles\(\"\.\.|"
                r"expanduser\(\)|Path\.home\(\) / \"\.qwen38\"|add_argument\(\"--sdk\"")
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
if grep -rIl "/home/" "$REL/bin" "$REL/README.md" "$REL/build/MANIFEST.json" "$REL/code/serve" 2>/dev/null; then fail=1; else echo "  none"; fi
echo "== static: no reads outside the release in the runtime code"
hits=$(cd "$REL/code" && grep -rn -E {patterns} --include=*.py serve host gen ref | grep -v -E {allow})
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
  cp -r "$REL/code" "$REL/build" "$C/" && ln -s "$(readlink -f "$REL/model")" "$C/model" \
    && ln -s "$(readlink -f "$REL/venv")" "$C/venv" && mkdir "$C/home"
  (cd "$C" && env -i PATH=/usr/bin:/bin HOME="$C/home" nice -n 10 timeout -k 30 1800 "$C/venv/bin/python" \
     "$C/code/tests/dry_load.py" --plan "$C/build/plan.json" --model "$C/model" > "$C/dry.log" 2>&1)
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
        print(remote(INSTALL_CODE.format(rel=q(rel), sha=sha), tar).strip())
        if a.cmd == "build":
            print(remote(INSTALL_BUILD.format(rel=q(rel), plan=q(a.plan), artifact=q(a.artifact), venv=venv,
                                              venv_src=q(a.venv_from) if a.venv_from else "", model=q(a.model),
                                              sha=sha), timeout=1800).strip())
        remote(PERMS.format(rel=q(rel), venv=venv, group=q(a.group)))
        print(f"release {a.name}: {rel} (commit {sha[:12]})")
    else:
        print(remote(CHECK.format(rel=q(rel), venv=venv, group=a.group, patterns=q(STATIC_PATTERNS),
                                  allow=q(STATIC_ALLOW), dry=0 if a.no_dry_load else 1), timeout=2400).strip())


if __name__ == "__main__":
    main()
