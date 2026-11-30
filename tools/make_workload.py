#!/usr/bin/env python3
"""Build a host/workloads/*.json workload from chat messages with the checkpoint's tokenizer and chat
template (the format host/generate.py reads: name, source, rendered_prompt, prompt_ids, max_new_tokens;
`expected_ids` only when a reference run supplies them).

    python3 tools/make_workload.py --model MODEL_DIR --spec SPEC.json --out host/workloads

The spec lists workloads as {name, messages: [{role, content}], max_new_tokens, note}. The prompt is
`chat_template.jinja` rendered with enable_thinking = false and add_generation_prompt = true (the
sunny_morning convention: an empty <think></think> block, then the answer), encoded by `tokenizer.json`
without added special tokens. Needs the `tokenizers` and `jinja2` modules (the SDK's cs_python has both).
`--check` re-renders sunny_morning and asserts its stored prompt_ids (the CPU reference's ids).
"""
import argparse
import json
from pathlib import Path

FLAGS = dict(enable_thinking=False, preserve_thinking=True, add_generation_prompt=True)


class ChatTemplate:
    """The checkpoint's chat template and tokenizer, rendered as the CPU reference renders them."""

    def __init__(self, model_dir):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer
        model = Path(model_dir)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(message):
            raise ValueError(message)

        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
        self.template = env.from_string((model / "chat_template.jinja").read_text())
        self.tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))

    def render(self, messages):
        return self.template.render(messages=messages, tools=None, **FLAGS)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def build(chat, spec):
    prompt = chat.render(spec["messages"])
    return dict(name=spec["name"],
                source="tools/make_workload.py: " + spec.get("note", "") +
                       " (chat_template.jinja, enable_thinking false; tokenizer.json)",
                messages=spec["messages"], template_flags=FLAGS, rendered_prompt=prompt,
                prompt_ids=chat.encode(prompt), max_new_tokens=spec["max_new_tokens"])


def dumps(work):
    """One key per line, as host/workloads/sunny_morning.json."""
    lines = [f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in work.items()]
    return "{\n" + ",\n".join(lines) + "\n}\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="directory (host/workloads)")
    p.add_argument("--check", type=Path, help="an existing workload whose prompt_ids must re-render (sunny_morning)")
    a = p.parse_args()
    chat = ChatTemplate(a.model)
    if a.check:
        work = json.loads(a.check.read_text())
        assert chat.encode(work["rendered_prompt"]) == work["prompt_ids"], "tokenizer does not reproduce " + a.check.name
        text = work["rendered_prompt"].split("user\n", 1)[1].split("<|im_end|>", 1)[0]
        assert build(chat, dict(name="x", messages=[dict(role="user", content=text)],
                                max_new_tokens=1))["prompt_ids"] == work["prompt_ids"], "template differs"
        print(f"{a.check.name}: template and tokenizer reproduce its prompt_ids")
    for spec in json.loads(a.spec.read_text())["workloads"]:
        work = build(chat, spec)
        path = a.out / f"{spec['name']}.json"
        path.write_text(dumps(work))
        print(f"{path}: {len(work['prompt_ids'])} prompt tokens, max_new_tokens {work['max_new_tokens']}")


if __name__ == "__main__":
    main()
