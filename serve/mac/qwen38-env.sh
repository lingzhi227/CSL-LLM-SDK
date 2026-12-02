# Shared settings of the Mac scripts qwen38-start, qwen38-chat and qwen38-stop (sourced, not run).
# They reach the ALCF user node cer-usn-01 through ~/bin/alcf-session.sh, whose SSH ControlMaster you open once
# with `sh ~/bin/alcf-session.sh start` (MFA). These scripts never authenticate themselves.
# Override with environment variables:
#   QWEN38_REL            required: your release directory on ALCF (built by tools/make_release.py)
#   QWEN38_ALCF_SESSION   the session script [~/bin/alcf-session.sh]
#   QWEN38_SSH_SOCKET     the ControlMaster's socket [alcf-session.sh's alcf_socket]
#   QWEN38_GATEWAY_LOGIN  user@gateway of that master [alcf-session.sh's alcf_gateway]
QWEN38_REL=${QWEN38_REL:-}
ALCF_SESSION=${QWEN38_ALCF_SESSION:-$HOME/bin/alcf-session.sh}
HELPER="python3 $HERE/qwen38_mac.py"

need_session() {
    if [ -z "$QWEN38_REL" ]; then
        echo "Set QWEN38_REL to your release directory on ALCF (the one tools/make_release.py built)," >&2
        echo "e.g. export QWEN38_REL=/projects/<your-project>/qwen38/release/rc3" >&2
        exit 2
    fi
    if [ ! -f "$ALCF_SESSION" ] || ! sh "$ALCF_SESSION" status > /dev/null 2>&1; then
        echo "The ALCF session is not open: run sh ~/bin/alcf-session.sh start first." >&2
        exit 2
    fi
}

on_node() {                     # run one shell command on cer-usn-01
    sh "$ALCF_SESSION" host "$1"
}

quote() {                       # one argument, quoted for the remote shell
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

# The tunnel rides on the session's ControlMaster: its socket and gateway, as alcf-session.sh defines them.
if [ -f "$ALCF_SESSION" ]; then
    eval "$(grep -E '^alcf_(gateway|control_dir|socket)=' "$ALCF_SESSION")"
fi
QWEN38_SSH_SOCKET=${QWEN38_SSH_SOCKET:-${alcf_socket:-}}
GATEWAY_LOGIN=${QWEN38_GATEWAY_LOGIN:-${alcf_gateway:-}}
