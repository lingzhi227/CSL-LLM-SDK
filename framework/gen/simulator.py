"""cslc flags of a program for the simulator, and what the simulator cannot do.

The host reaches a program through `channels` memcpy channels, each of which serves a run of rows. The simulator of SDK 2.10.1 corrupts its memory and dies, without a useful
message, if a channel serves a single row that is transferred by itself: "Caught signal 11", "stack smashing detected", "Stopping due to fatal error", or a host that
"received length (0 bytes) .. could be a kernel stall". It looks like a fault of the program, some transfers after the start.

Measured with one program of two columns and nothing but transfers of single rows, 4 to 24 rows and 1 to 16 channels (framework/tests/probe_channels.py): with more than one
channel it dies with fewer than two rows per channel, and if the last channel is left with exactly one row. The CS-3 has no such limit.
"""
from typing import List


def channels_ok(rows: int, channels: int) -> bool:
    """Can the simulator run a program of `rows` rows with this many host channels?"""
    per_channel = -(-rows // channels)
    return channels == 1 or (rows >= 2 * channels and rows != (channels - 1) * per_channel + 1)


def most_channels(rows: int, limit: int = 16) -> int:
    """The largest number of channels that the simulator can take (more channels: faster uploads)."""
    return next(c for c in range(limit, 0, -1) if channels_ok(rows, c))


def check_channels(rows: int, channels: int) -> None:
    if not channels_ok(rows, channels):
        raise SystemExit(f"--channels {channels}: the simulator dies with {channels} host channels on {rows} rows (framework/gen/simulator.py); "
                         f"the most it can take is {most_channels(rows, channels)}")


def cslc_args(columns: int, rows: int, channels: int = 1, fabric: str = "") -> List[str]:
    """Flags for a program of columns x rows PEs on the smallest fabric that holds it and memcpy's columns, or on `fabric` ("762,1172": the CS-3's; no limit on channels)."""
    if not fabric:
        check_channels(rows, channels)
    return ["--arch=wse3", f"--fabric-dims={fabric or f'{columns + 7},{rows + 2}'}", "--fabric-offsets=4,1", "--memcpy", f"--channels={channels}"]
