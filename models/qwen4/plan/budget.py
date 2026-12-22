"""Area budget of the wafer: what each choice of formats leaves for the KV pools, in positions. python3
models/qwen4/plan/budget.py

Counts PEs only; the real floorplan has to place rectangles and loses some of them (WASTE). Bytes per PE marked (est)
become measured numbers when the programs have been linked.
"""
PES = 755 * 1170
REGION = 129 * 129                                   # one layer: 128 x 128 cells, stream column, mid row
WASTE = 0.02                                         # (est) strips and corners that no rectangle fills
# n-gram rows of 32 bytes in a table PE: links and is right in the simulator at this size (tests/test_ngram.py)
ROWS_2BIT = 1376
TABLE_ROWS = 160_003_584
VOCAB_PE = 43_000                                    # (est) bytes of tables in a vocabulary PE
CACHE_PE = 40_000                                    # (est) bytes of K, V and index keys in a cache PE
CACHE_SHARE = 0.85  # (est) cache PEs among the pool's PEs (the others: softmax, selection, band)
POS = 10 * (2 * 2 * 256 + 128 / 4)                   # values per position, 10 sparse layers
CELL_SPARE = 0                                       # bytes per cell used for something else


def table_pes(bits): return TABLE_ROWS / int(ROWS_2BIT * 2 / bits)


def positions(bits, kv_bytes, head_bytes, embed_bytes, mtp=True):
    vocab = 248320 * 2048 * (head_bytes + embed_bytes) / VOCAB_PE * 35 / 32          # 3 columns of 35 are not tables
    left = PES * (1 - WASTE) - (40 + mtp) * REGION - table_pes(bits) - vocab
    return left, left * CACHE_SHARE * CACHE_PE / (POS * kv_bytes), vocab


if __name__ == "__main__":
    print(f"{PES:,} PEs; 40 regions {40 * REGION:,} ({40 * REGION / PES:.0%}), drafting layer {REGION:,}")
    print("table bits | table PEs | head, embedding | vocabulary PEs | left for KV | positions at f16 | at FP8")
    for bits in (2, 2.5, 3, 4):
        for hb, eb, n in ((2, 2, "f16, f16"), (2, 1, "f16, 8 bit"), (1, 1, "8 bit, 8 bit")):
            l, p2, v = positions(bits, 2, hb, eb)
            _, p1, _ = positions(bits, 1, hb, eb)
            print(f"{bits:10} | {table_pes(bits):9,.0f} | {n:15} | {v:14,.0f} | {l:11,.0f} | {max(0, p2):16,.0f} | {max(0, p1):8,.0f}")
