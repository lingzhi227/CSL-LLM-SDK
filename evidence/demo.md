# Demo: Qwen3.8-27B-FP8 on one CS-3 (rc2), chatting from a Mac

A terminal chat (`client.py`) on a MacBook, through an SSH tunnel to the server on ALCF's cer-usn-01, on the rc2
release (run `svc-accept-rc2-hw-002`, 2026-11-30). The bracketed line after each reply is what the client prints:

* the decode speed, by the wafer's own clock;
* the first token, as the Mac saw it, with the wafer's prefill of the new tokens and the positions already on the
  chip;
* the tokens generated;
* the context used and left.

The `[client: ...]` part is the rate at which the tokens arrived on the Mac. Long replies are cut here after their
first lines; `svc-accept-rc2-hw-002/transcript.md` has them whole.

The first conversation starts with a 13K-token document and runs into the context limit: the last reply is clipped
at 18,496 positions, and the server refuses the next turns. `/new` then starts a second conversation on the chip,
without reloading the program, at short-context speed.

*new conversation*

**You:** Below is a technical design document from this project. Read it, then list its five most important points.

# Paged FP8 KV cache: lean cache PEs, breadth-first pages, pools beside the attention band

Status: the pool is bit-exact in the simulator and on CS-3 (one and two sub-pools, near-first and th ... *[32,421 characters in all]*

**Qwen3.8 (CS-3):** Based on the technical design document, here are the five most important points:

1.  **Bit-Exact FP8 KV Cache Implementation:** The system implements a Paged FP8 KV cache that is bit-exact against both the simulator and the CS-3 hardware. It uses a specific FP8 format (E4M3 codes with E8M0 scales per 32-dim slice) that allows for lossless decoding into f16/bf16, ensuring the attention results match the reference implementation exactly. This format is now part of the production model, passing the tie-aware gate on the `sunny_morning` test case.

*... [1,981 more characters]*

`[wafer 341.1 tok/s | first token 28.70 s (prefill 11925 tok, 28.63 s) | 592 tokens | context 12,516 / 18,496, 5,980 left] [client: 591 chunks in 1.75 s after the first, 338 tok/s received]`

**You:** Which part of the document is about the FP8 format of the cache, and how many bytes does one position take?

**Qwen3.8 (CS-3):** The part of the document about the FP8 format of the cache is **Section 1: "The FP8 format and the numerics"**.

According to this section, one position takes **264 bytes** per KV group for the FP8 format.

The calculation provided in the text is:
*   **4 layers** × (32 K codes + 32 V codes + an E8M0 byte each) = **264 B** (FP8).

(Note: The document specifies this is "per slot and layer" in the bullet points, but Section 3 clarifies the total per position/slot across all layers as 264 B for FP8, compared to 512 B for f16).

`[wafer 337.6 tok/s | first token 0.21 s (prefill 38 tok, 0.11 s, 12,516 resident) | 159 tokens | context 12,712 / 18,496, 5,784 left] [client: 158 chunks in 0.48 s after the first, 329 tok/s received]`

**You:** Now write a detailed, step-by-step tutorial that explains everything in the document, as long as you can.

**Qwen3.8 (CS-3):** # Comprehensive Tutorial: Paged FP8 KV Cache Architecture

This tutorial provides a deep dive into the technical design of the **Paged FP8 KV Cache** system. It covers the numerical formats, hardware architecture, memory management, data flow, and performance characteristics.

---

## Part 1: The Numerical Foundation (FP8 KV Cache)

### 1.1 Why FP8?

*... [7,933 more characters]*

`[wafer 324.8 tok/s | first token 0.20 s (prefill 36 tok, 0.11 s, 12,712 resident) | 2375 tokens | context 15,122 / 18,496, 3,374 left] [client: 2374 chunks in 7.32 s after the first, 325 tok/s received]`

**You:** Continue the tutorial with even more detail and a worked example for every section.

**Qwen3.8 (CS-3):** # Advanced Tutorial: Paged FP8 KV Cache – Deep Dive & Worked Examples

This continuation provides a granular, step-by-step breakdown of the Paged FP8 KV Cache system. We will dissect the numerical precision, the hardware dataflow, the memory management algorithms, and the performance modeling, providing a **worked example** for each major component.

---

## Part 1: Deep Dive into FP8 Numerics

### 1.1 The E4M3FN + E8M0 Codec
The core innovation is the specific pairing of **E4M3FN** (codes) and **E8M0** (scales). This is not a standard FP8 format but a custom block-wise quantization scheme.

**Why this specific combination?**

*... [8,293 more characters]*

`[wafer 300.7 tok/s | first token 0.19 s (prefill 29 tok, 0.09 s, 15,122 resident) | 3346 tokens | context 18,496 / 18,496, 0 left] [client: 3346 chunks in 11.12 s after the first, 301 tok/s received]`

**You:** Keep going: add a glossary and a list of common mistakes, in as much detail as you can.

*error: the conversation has 18533 tokens and the context holds 18496: start a new conversation*

**You:** Is there still room for one more question?

*error: the conversation has 18520 tokens and the context holds 18496: start a new conversation*

*new conversation*

**You:** Write a short Python function is_palindrome(s) that ignores case, spaces and punctuation.

**Qwen3.8 (CS-3):** ```python
def is_palindrome(s: str) -> bool:
    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())
    return cleaned == cleaned[::-1]
```

`[wafer 528.8 tok/s | first token 1.41 s (prefill 53 tok, 0.10 s) | 44 tokens | context 96 / 18,496, 18,400 left] [client: 43 chunks in 0.16 s after the first, 263 tok/s received]`

**You:** Add type hints and three doctest examples to it.

**Qwen3.8 (CS-3):** ```python
def is_palindrome(s: str) -> bool:
    """
    Check if a string is a palindrome, ignoring case, spaces, and punctuation.

    >>> is_palindrome("A man, a plan, a canal: Panama")
    True
    >>> is_palindrome("race a car")
    False
    >>> is_palindrome("Was it a car or a cat I saw?")
    True
    """
    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())
    return cleaned == cleaned[::-1]
```

`[wafer 525.7 tok/s | first token 0.12 s (prefill 25 tok, 0.05 s, 96 resident) | 124 tokens | context 244 / 18,496, 18,252 left] [client: 123 chunks in 0.24 s after the first, 513 tok/s received]`

**You:** What are its time and extra-space complexity? Show a version that uses O(1) extra space.

**Qwen3.8 (CS-3):** **Complexity of the current version:**
*   **Time:** $O(n)$, where $n$ is the length of the string. We iterate through the string once to clean it and once to compare (or slice, which is also $O(n)$).
*   **Extra Space:** $O(n)$, because we create a new `cleaned` string of length up to $n$.

**O(1) Extra Space Version:**

To achieve $O(1)$ extra space, we avoid creating a new string. Instead, we use two pointers (`left` and `right`) that start at the ends of the original string and move inward, skipping non-alphanumeric characters on the fly.

```python
def is_palindrome(s: str) -> bool:
    """
    Check if a string is a palindrome, ignoring case, spaces, and punctuation.

*... [996 more characters]*

`[wafer 517.8 tok/s | first token 0.16 s (prefill 35 tok, 0.07 s, 244 resident) | 456 tokens | context 734 / 18,496, 17,762 left] [client: 455 chunks in 0.86 s after the first, 529 tok/s received]`

**You:** In two sentences, what have we done in this conversation so far?

**Qwen3.8 (CS-3):** We defined a Python function to check for palindromes while ignoring case, spaces, and punctuation, initially using a string cleaning approach and later optimizing it to use two pointers for O(1) extra space. We also added type hints and doctest examples to the function throughout the process.

`[wafer 512.4 tok/s | first token 0.19 s (prefill 28 tok, 0.06 s, 734 resident) | 60 tokens | context 821 / 18,496, 17,675 left] [client: 59 chunks in 0.07 s after the first, 896 tok/s received]`

