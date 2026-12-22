"""A vLLM plugin: drafts from outside.  Put this directory on PYTHONPATH and start vLLM with speculative_config method "ngram"; its proposer is then replaced in every worker process.
vLLM finds the plugin through an entry point (group vllm.general_plugins, name wafer_draft, value wafer_draft:register) in a wafer_draft-0.1.dist-info/ beside
this file; gpu/chain-b2v.sh writes it.

    WAFER_DRAFT=file:PATH     PATH (on the node) holds a number n, read before every pass: n drafts of real text that do not continue this one, so that a pass checks n + 1 tokens and accepts none.  For the time of a check (gpu/verify_time.py)
    WAFER_DRAFT=head          start vLLM with method "eagle3" and a head: the head is not run, real text that does not continue this one comes instead, always num_speculative_tokens of it.  This is vLLM's fast path (asynchronous, CUDA graphs);
                              the "ngram" path above is synchronous and runs these passes without graphs: 16 to 18 ms where the fast path needs 5
    WAFER_TEXT=FILE.json      {"prompt": [...]} or a list: the real text

The place where drafts of a wafer come in later (B6): the same function, with a connection instead of a file."""
import json
import os


def register():
    mode = os.environ.get("WAFER_DRAFT", "")
    if not mode:
        return
    d = json.load(open(os.environ["WAFER_TEXT"]))
    text, at = d["prompt"] if isinstance(d, dict) else d, [0]
    if mode == "head":
        import torch
        from vllm.v1.spec_decode import eagle
        on_card = []

        def from_outside(self, target_token_ids, target_positions, target_hidden_states, next_token_ids, *a, **kw):
            if not on_card:
                on_card.append(torch.tensor(text, device=next_token_ids.device, dtype=torch.int64))
            b, k = next_token_ids.shape[0], self.num_speculative_tokens
            at[0] = (at[0] + 97) % (len(text) - (b + 1) * (k + 50))
            return on_card[0][at[0]:at[0] + b * k].view(b, k)

        eagle.SpecDecodeBaseProposer.propose = from_outside
        return
    from vllm.v1.spec_decode import ngram_proposer as m
    path = mode.split(":", 1)[1]

    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        if len(sampled_token_ids) == 1024 and not any(sampled_token_ids):    # the call that warms the original
            return [[] for _ in sampled_token_ids]
        try:
            n = min(int(open(path).read() or 0), self.k)
        except (OSError, ValueError):
            n = 0
        out = []
        for i, s in enumerate(sampled_token_ids):
            if not len(s) or not n:
                out.append([])
                continue
            at[0] = (at[0] + 97) % (len(text) - 200)
            out.append([int(x) for x in text[at[0]:at[0] + n]])
        return out

    m.NgramProposer.propose = propose
