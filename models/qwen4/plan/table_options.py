"""Where does the n-gram table live? Speed and context of the choices. python3 models/qwen4/plan/table_options.py

Measured: the host's round trip on the CS-3, 1.2 to 1.3 ms for 1 to 16 words (CSL-LLM-SDK
  models/qwen38/docs/serving.md; 1,024 words per token add about 0.02 ms at the measured 200 MB/s); KL of the table
  formats (E1).
Model: cycles of a stage (docs/design.md), bytes per PE (plan/budget.py), tokens per round E (not measured yet for
  Qwen4's drafting layer)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.plan.budget import CACHE_PE, CACHE_SHARE, PES, POS, REGION, WASTE, positions      # noqa: E402

CLOCK, RTT = 749e6, 1.25e-3
L = (30 * 25500 + 10 * 30000 + 40 * 600 + 13000) / CLOCK         # one token through all regions, the head included
D1, D = 48000 / CLOCK, 35000 / CLOCK                             # the first draft, each further position


def speed(E, rtt): return E / (L + rtt + (D1 + (E - 1) * D if E > 1 else 0))


if __name__ == "__main__":
    vocab = positions(2, 1, 1, 1)[2]
    free = PES * (1 - WASTE) - 41 * REGION - vocab
    host = free * CACHE_SHARE * CACHE_PE / POS
    print(f"one token through the wafer: {L * 1e3:.2f} ms")
    print(f"{'':34}| plain | drafts E = 2, 3, 4 (tokens/s) | positions FP8 cache | f16 cache | KL of the table alone")
    f = lambda n, rtt, pos, kl: print(f"{n:34}| {speed(1, rtt):5.0f} | "
        + ", ".join(f"{speed(e, rtt):5.0f}" for e in (2, 3, 4)) + f"           | {pos:19,.0f} | {pos / 2:9,.0f} | {kl}")
    f("2-bit table on the wafer", 0, positions(2, 1, 1, 1)[1], "0.088 (0.070 with exact rows for known n-grams)")
    f("exact table in the host's memory", RTT, host, "0 (the checkpoint's BF16 rows)")
    print("official FP8 release, table alone: KL 0.019. A 4-bit table (0.035) needs 232,563 PEs and does not fit beside 40 regions.")
