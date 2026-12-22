"""Virtual disaggregated decoding: move the decode state of a language model from a GPU host to a wafer host and continue from it.

The state really moves and the decoder really continues from it.  Only the speed of the link is not what co-located machines would
have, so every stage is timed and the timeline can be recomputed under a link model (vdd/clock.py).  Design: vdd/README.md.
"""
