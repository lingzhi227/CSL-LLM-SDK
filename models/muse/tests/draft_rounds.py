"""What the driver (csl/driver.csl) must ask of the drafter in one turn, from the text and the drafts alone: used by tests/test_loop.py with the drafter's stand-in (gen/draft_stub.py)."""

BLOCK = 6


def table(tokens, n, size, P, wrong, vocab):
    """[size][6] drafts for every position that can be an anchor: the text's own next tokens, with a wrong one wherever wrong(position) says so. tokens: the whole text, the first n are the prompt."""
    out = []
    for p in range(size):
        row = []
        for q in range(p + 1, p + 1 + BLOCK):
            t = tokens[q] if q < len(tokens) else 0
            row.append((t + 1) % vocab if wrong(q) else t)
        out.append(row if p >= n else [0] * BLOCK)
    return out


def commands(tokens, n, P, drafts, ring=1032):
    """[(new context positions, block, first position)] of a turn from position 0 that ends with the last token"""
    out, c = [], 0
    for p in range(n):
        if p + 1 - c == BLOCK and p + 1 < n:           # the last positions of the prompt go with the first block
            if p + ring >= n: out.append((BLOCK, 0, p + 1))
            c = p + 1
    p, last = n, len(tokens) - 1                       # the last token ends the turn and is not fed
    while p < last:
        out.append((p - c, P, p))
        c = p
        k = 0
        while k < P - 1 and p + 1 + k < len(tokens) and drafts[p][k] == tokens[p + 1 + k]:
            k += 1
            if p + k < last: out.append((1, 0, c + 1)); c += 1          # a right guess: the position before it goes into the context at once (the last token ends the turn first)
        p = p + 1 + k                                  # the next token that is not a right draft
    if c != last: out.append((last - c, 0, last))
    return out
