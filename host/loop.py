"""Host-driven token loop (engine v0): one pass of the 64 layers per position.

A device runs the decoder layers and keeps the per-conversation state (KV cache,
GDN recurrent and conv state). It implements

    reset()                    start a new conversation (empty cache and state)
    forward(h_bits, position)  bf16 bits [hidden] after the embedding -> bf16 bits
                               [hidden] after the last layer (before the final norm)

The host does everything outside the layers: embedding lookup, final norm, head,
argmax and sequencing. Prefill feeds the prompt one position at a time, the order
the device runs in; only the last prompt position goes through the head.

A device with the head on it (`emits_tokens`, host/wafer_device.py with a gen/wafer.py --head
program) implements step(h_bits, position) -> token instead: the host head is skipped; given a
`head` anyway, the loop also runs it on the device's last h (device.last_h()) and records both
tokens (a diagnostic: `head_check`).
Milestone B moves the loop onto the wafer and verifies several positions per pass.

`generate_streamed` is the same greedy loop with streamed MTP verify (docs/mtp.md): k drafts per pass,
the wafer's order of positions, rollback on the first rejection; it must emit generate()'s tokens.

Oracle mode (`force_ids`): feed a given token sequence (a device run's output)
instead of the argmax and record, per step, what the head would have chosen and
which ids tie at the maximum. `tie_aware_divergence` then checks a device run
against the oracle evaluated on the device's own prefix.
"""
import time


def generate(device, embedding, head, prompt_ids, max_new_tokens, eos_ids, force_ids=None, log=None):
    """Greedy generation (or oracle mode with `force_ids`). Returns ids and per-step records."""
    assert prompt_ids, "empty prompt"
    eos = set(eos_ids)
    device.reset()
    steps = []
    started = time.monotonic()
    emits = getattr(device, "emits_tokens", False)
    for position, token in enumerate(prompt_ids[:-1]):
        t0 = time.monotonic()
        (device.step if emits else device.forward)(embedding.row(token), position)
        steps.append(dict(position=position, input=int(token), device_s=time.monotonic() - t0))
        if log:
            log(f"prefill position {position}: {steps[-1]['device_s']:.2f} s")
    prefill_s = time.monotonic() - started

    limit = len(force_ids) if force_ids is not None else max_new_tokens
    generated = []
    position, token = len(prompt_ids) - 1, int(prompt_ids[-1])
    while len(generated) < limit:
        t0 = time.monotonic()
        forced = int(force_ids[len(generated)]) if force_ids is not None else None
        if emits:                                  # the head ran on the device
            choice = device.step(embedding.row(token), position)
            t1 = time.monotonic()
            top = {}
            if head is not None:
                host_choice, host_top = head.step(device.last_h(), forced)
                top = dict(head_check=dict(host_token=host_choice, agrees=host_choice == choice, **host_top))
        else:
            h = device.forward(embedding.row(token), position)
            t1 = time.monotonic()
            choice, top = head.step(h, forced)
        inp, token = token, (forced if forced is not None else choice)
        generated.append(token)
        steps.append(dict(position=position, input=inp, output=token, choice=choice,
                          device_s=t1 - t0, head_s=time.monotonic() - t1, **top))
        if log:
            gap = top.get("gap", top.get("head_check", {}).get("gap"))
            log(f"position {position}: token {token}" + (f" (head: {choice})" if choice != token else "")
                + (f" gap {gap:.4g}" if gap is not None else "")
                + (f" host head {top['head_check']['host_token']}" if "head_check" in top else "")
                + f" device {t1 - t0:.4f} s head {steps[-1]['head_s']:.2f} s")
        position += 1
        if force_ids is None and token in eos:
            break
    return dict(prompt_ids=[int(t) for t in prompt_ids], generated_ids=generated,
                eos_reached=bool(generated) and generated[-1] in eos,
                prefill_s=prefill_s, total_s=time.monotonic() - started, steps=steps)


def generate_streamed(device, embedding, head, drafter, prompt_ids, max_new_tokens, eos_ids, k, log=None,
                      checkpoint=None, resume=None):
    """Greedy generation with streamed MTP verify (docs/mtp.md §4.1), in the wafer's order.

    A pass starts at the last verified position n with x_{n+1} known. The drafter proposes d_1 .. d_k
    (`drafter.chain`); the device runs positions n+1 .. n+k+1 on [x_{n+1}, d_1 .. d_k], all of them, as the
    wafer's regions do before the first verdict; then the head takes the outputs in order and emits
    tokens until the first one that differs from the next draft (or the bonus after d_k). The positions
    after it were stale: the next pass recomputes from there, so the device must accept
    forward(h, p) back to the last verified position + 1 (EmuDevice(versions=k + 1)).
    drafter: reset(); observe(p, x_{p+1}, n_p) for prompt positions (its KV slot p); chain(x_{n+1}, n_n, n, k)
    -> k draft ids (host.mtp.MtpDrafter, or a test drafter). n_p = head.normed(h_p).
    Returns generate()'s record (steps of the verified positions only) plus `passes` and `h` (verified
    position -> device output bits), so a test can compare it with generate() bit for bit.

    Long runs (the whole model on the emulator) can stop and resume: `checkpoint(loop)` is called after the
    prefill (loop["stage"] = "prefill") and after every pass ("pass") with the loop's own state, plain data
    the caller saves together with the device's and the drafter's state (it may raise to stop the run).
    `resume` = such a state with the device restored: the loop continues from it. A "prefill" state can be
    shared by several runs (it holds the prompt positions' outputs `prompt_h`): with resume_drafter=False
    in it the drafter is reset and its prompt pairs are replayed from them."""
    assert prompt_ids and k >= 0
    eos = set(eos_ids)
    started = time.monotonic()
    if resume is None:
        device.reset()
        drafter.reset()
        x = [int(t) for t in prompt_ids]
        prompt_h = []
        for position in range(len(x) - 1):                              # prefill: certain positions
            h = device.forward(embedding.row(x[position]), position)
            prompt_h.append(h)
            drafter.observe(position, x[position + 1], head.normed(h))
        n = len(x) - 1                                                  # the last prompt position
        h = device.forward(embedding.row(x[n]), n)
        token, top = head.step(h)
        x.append(token)
        loop = dict(stage="prefill", x=x, prompt_h=prompt_h, prefill_s=time.monotonic() - started, n=n,
                    token=token, n_bits=head.normed(h), generated=[token], passes=[], outs={n: h},
                    steps=[dict(position=n, input=x[n], output=token, choice=token, **top)])
        if checkpoint:
            checkpoint(loop)
    else:
        loop = dict(resume, x=list(resume["x"]), generated=list(resume["generated"]), passes=list(resume["passes"]),
                    outs=dict(resume["outs"]), steps=list(resume["steps"]))
        if not loop.pop("resume_drafter", True):                       # a shared prefill: replay the prompt pairs
            drafter.reset()
            for position, h in enumerate(loop["prompt_h"]):
                drafter.observe(position, loop["x"][position + 1], head.normed(h))
    x, generated, steps, passes, outs = loop["x"], loop["generated"], loop["steps"], loop["passes"], loop["outs"]
    n, n_bits, token = loop["n"], loop["n_bits"], loop["token"]
    while len(generated) < max_new_tokens and token not in eos:
        drafts = drafter.chain(x[n + 1], n_bits, n, k) if k else []
        hs = [device.forward(embedding.row(t), n + 1 + j) for j, t in enumerate([x[n + 1]] + drafts)]
        for j, hj in enumerate(hs):                                     # verdicts in position order
            p = n + 1 + j
            token, top = head.step(hj)
            x.append(token)
            generated.append(token)
            outs[p] = hj
            steps.append(dict(position=p, input=x[p], output=token, choice=token, pass_index=len(passes), **top))
            if token in eos or len(generated) >= max_new_tokens or j == len(drafts) or token != drafts[j]:
                break
        passes.append(dict(start=n, drafts=drafts, accepted=j))
        if log:
            log(f"pass {len(passes) - 1} at {n}: drafts {drafts}, accepted {j}, tokens {x[n + 2:p + 2]}")
        n, n_bits = p, head.normed(hj)
        if checkpoint:
            loop.update(stage="pass", n=n, n_bits=n_bits, token=token)
            checkpoint(loop)
    return dict(prompt_ids=[int(t) for t in prompt_ids], generated_ids=generated,
                eos_reached=generated[-1] in eos, prefill_s=loop["prefill_s"], total_s=time.monotonic() - started,
                steps=steps, passes=passes, h=outs)


def compare(generated, expected):
    """Exact token agreement with a reference sequence: first divergence index or None."""
    for i, (a, b) in enumerate(zip(generated, expected)):
        if a != b:
            return i
    return None if len(generated) == len(expected) else min(len(generated), len(expected))


GATE_DELTA = 0.5      # logits: a near-tie of a few bf16 steps (measured device-vs-oracle margin noise ~0.2)


def gate_divergence(device_ids, oracle, delta=GATE_DELTA):
    """The engine gate (docs/host.md): first generated index where the device's token is neither among
    the oracle's tied maxima nor the oracle's runner-up within `delta` logits of its maximum, or None;
    plus the indices accepted only as near-ties. oracle = `generate(..., force_ids=device_ids)` record
    (its steps carry top2_ids / top2_logits / forced_logit). A wrong kernel moves tokens by whole logits
    or far down the ranking and still fails; numerics that differ from torch's in the last bf16 bits pass."""
    decode = [s for s in oracle["steps"] if "ties" in s]
    assert len(decode) == len(device_ids), "oracle must be run on the device's ids"
    near = []
    for i, (t, s) in enumerate(zip(device_ids, decode)):
        if t in s["ties"]:
            continue
        top, second = s["top2_logits"][0], s["top2_logits"][1]
        f = s.get("forced_logit")
        if f is not None and f >= second and top - f <= delta:
            near.append(i)
            continue
        return i, near
    return None, near


def tie_aware_divergence(device_ids, oracle):
    """First generated index where the device's token is not among the oracle's
    tied-maximum ids (oracle = `generate(..., force_ids=device_ids)` record), or None."""
    decode = [s for s in oracle["steps"] if "ties" in s]
    assert len(decode) == len(device_ids), "oracle must be run on the device's ids"
    for i, (t, s) in enumerate(zip(device_ids, decode)):
        if t not in s["ties"]:
            return i
    return None
