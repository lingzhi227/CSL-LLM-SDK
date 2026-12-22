"""Qwen4's chat format on the CPU side: encode, decode, the study's prompts.

The format is the one of the checkpoint's encoding_qwen4.py: a system message that states the reasoning effort, then
every assistant turn starts with a think block and the content follows `</think>` directly, with nothing between
them. That matters: a blank line there, which other models use, derails this model for hundreds of tokens
(experiments/E1-precision/README.md).
"""
from pathlib import Path

from tokenizers import Tokenizer

PROMPTS = {                                                    # name: (reasoning effort, text)
    "chat_lisbon": ("off", "I have one free afternoon in Lisbon. What should I do, and in what order?"),
    "code_lru": ("off", "Write a Python class implementing an LRU cache with O(1) get and put, then explain how it works."),
    "math_trains": ("high", "Two trains start 300 km apart and drive toward each other at 70 km/h and 80 km/h. A bird flies at 120 km/h back and forth between them until they meet. "
                            "How far does the bird fly, and how far has it flown when it reaches the second train for the first time?"),
    "chinese_history": ("off", "请用中文简要介绍一下丝绸之路的历史意义，并列出三个重要城市。"),
    "json_tool": ("off", "Return a JSON object with the fields name, capital, population_millions and languages for Switzerland, Japan and Brazil. Output only the JSON."),
}


class Chat:
    def __init__(self, model):
        self.tok = Tokenizer.from_file(str(Path(model) / "tokenizer-compat" / "tokenizer.json"))
        i = self.tok.token_to_id
        self.im, self.end, self.eos, self.think, self.unthink = i("<|im_start|>"), i("<|im_end|>"), i("<|endoftext|>"), i("<think>"), i("</think>")
        assert (self.im, self.end, self.eos) == (248045, 248046, 248044)

    def enc(self, s): return self.tok.encode(s, add_special_tokens=False).ids
    def decode(self, ids): return self.tok.decode(ids, skip_special_tokens=False)
    def turn(self, role, s): return [self.im] + self.enc(role + "\n" + s) + [self.end] + self.enc("\n")

    def prompt(self, text, effort="high"):
        """one user message, ready for the reply; effort "off" pre-fills an empty think block"""
        ids = self.turn("system", f"Reasoning effort is set to {effort}.") + self.turn("user",
            text) + [self.im] + self.enc("assistant\n")
        return ids + ([self.think, self.unthink] if effort == "off" else [self.think])
