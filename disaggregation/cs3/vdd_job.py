#!/usr/bin/env python3
r"""V1 and V2 as a job of framework/tools/alcf_job.py, which runs a test from the repository root as `PYTHON test.py ARGS --mode hw --artifact FILE`.

    python3 framework/tools/alcf_job.py submit split-v1-001 --layout hw/gptoss20b/layout.csl --channels 16 --compile-mem 64 --reuse-only \
        --include disaggregation/prompts --deadline 3600 \
        --test "disaggregation/cs3/vdd_job.py self_transfer --dir hw/gptoss20b --model MODEL --prompt disaggregation/prompts/long_8000.json --out v1.json"

The first word chooses vdd.self_transfer (V1) or vdd.from_gpu (V2); the rest are that driver's own options (python3 -m vdd.self_transfer --help).
`--mode hw` is dropped, `--artifact` is passed on."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                # disaggregation/, for the package vdd

from vdd import from_gpu, self_transfer                                    # noqa: E402

DRIVERS = {"self_transfer": self_transfer, "from_gpu": from_gpu}


def main() -> int:
    argv = sys.argv[1:]
    if "--mode" in argv:
        i = argv.index("--mode")
        if argv[i + 1] != "hw":
            raise SystemExit("only --mode hw: the drivers run on a CS-3")
        del argv[i:i + 2]
    if not argv or argv[0] not in DRIVERS:
        raise SystemExit(__doc__)
    sys.argv = [f"vdd.{argv[0]}"] + argv[1:]
    return DRIVERS[argv[0]].main() or 0


if __name__ == "__main__":
    raise SystemExit(main())
