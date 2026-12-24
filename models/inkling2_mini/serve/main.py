#!/usr/bin/env python3
"""Inkling 2 Mini on a CS-3 behind an OpenAI-compatible API (framework/serve/server.py).

    python models/inkling2_mini/serve/main.py --model MODEL --packed PACKED --wafer hw/inkling2_mini --artifact ARTIFACT --port 8000 --key-file KEY
    python models/inkling2_mini/serve/main.py --model MODEL --stub TRANSCRIPTS        # no hardware: replays recorded replies, to try the API and clients
    ... --encoder "PYTHON models/inkling2_mini/serve/encoder.py MODEL --threads 8"      # the command of a process that makes the vectors of images (images.Worker): for a wafer without the
                                                                                      # encoder, and for pictures that are too large for the wafer's
A program with the image encoder on the wafer (gen/wafer.py --encoder) takes images without --encoder.

MODEL: the checkpoint. PACKED: its weights in the wafer's layout (tools/convert.py). WAFER: the directory with the program's plan.json.
The server starts before the CS-3 is there; /health says how far the loading is.
"""
import argparse
import json
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.serve.server import ApiError, Job, Service, Session, serve        # noqa: E402
from models.inkling2_mini.encoder import OnWafer                                # noqa: E402
from models.inkling2_mini.host import engine                                    # noqa: E402
from models.inkling2_mini.images import Images, Worker, of_part                 # noqa: E402
from models.inkling2_mini.serve.chat import Chat                                # noqa: E402

NAME = "inkling-2-mini"


class TextService(Service):
    """framework's Service, but messages go to the chat format as they came: names, call ids and earlier thinking count there. Without a reasoning_effort it is the template's default.
    images (images.Images): a request's images are encoded before it queues for the wafer; its `timings` say how many, their tokens and the seconds in the encoder."""

    images = None

    def job(self, body) -> Job:
        t0 = time.monotonic()
        self.check_ready()
        msgs, tools = body.get("messages"), body.get("tools")
        if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs): raise ApiError(400, "messages must be a non-empty list of objects")
        n = body.get("max_completion_tokens") or body.get("max_tokens") or self.default_max
        if not isinstance(n, int) or n < 1: raise ApiError(400, "max_tokens must be a positive integer")
        if self.images: self.images.clear()
        try: ids = self.chat.prompt(msgs, tools if body.get("tool_choice") != "none" else None, body.get("reasoning_effort"))
        except KeyError as e: raise ApiError(400, f"cannot render the messages: {e} is missing") from e
        except (ValueError, TypeError, AttributeError) as e: raise ApiError(400, f"cannot render the messages: {e}") from e
        except RuntimeError as e: raise ApiError(503, f"{e}: try again", "encoder_error") from e
        top = self.session.e.max_positions
        if len(ids) >= top: raise ApiError(400, f"the prompt has {len(ids)} tokens, the wafer holds {top}", "context_length_exceeded")
        j = Job("chat", ids, n, self.chat.reply())
        j.t0 = t0
        if self.images and self.images.made.pictures: m = self.images.made; j.timings = dict(images=m.pictures, image_tokens=m.tokens, encoder_s=round(m.seconds, 4))
        self.jobs.put(j)
        return j


def keep(directory):
    """for --record: the pictures, by number"""
    directory.mkdir(parents=True, exist_ok=True)
    return lambda k, data: (directory / str(k)).write_bytes(data)


def open_wafer(a, chat, vector, encoder=None):
    def go(note):
        from models.inkling2_mini.host.device import Device
        from models.inkling2_mini.gen.wafer import plan_from_json
        from models.inkling2_mini.host.wafer import WaferOnDevice
        from models.inkling2_mini.ref.checkpoint import Checkpoint
        plan, ck = plan_from_json(json.loads((Path(a.wafer) / "plan.json").read_text())), Checkpoint(a.model)
        tables = engine.Tables(ck)                                               # (reads the whole head table: before a CS-3 is taken)
        note("waiting for a CS-3 and loading the program")
        dev = Device(a.artifact, a.mode)
        try:
            wafer, strip = WaferOnDevice(dev, plan), engine.Strip(dev, plan.vocab)
            note("loading the regions' weights")
            wafer.load(a.packed, ck)
            note("loading the vocabulary")
            tables.load_to(strip)
            wafer.start()
        except BaseException:
            dev.stop()
            raise
        if encoder: encoder.region = wafer.encoder

        def close():
            if encoder: encoder.region = None
            dev.stop()
        return Session(engine.Engine(strip, a.positions, a.wave, a.guesses, vector=vector), chat.stops, engine.CLOCK), close
    return go


def open_stub(a, chat, vector, encoder=None):
    def go(note):
        from models.inkling2_mini.serve.stub import StubStrip
        note("replaying recorded replies")
        strip = StubStrip([json.loads(f.read_text()) for f in sorted(Path(a.stub).glob("*.json"))], a.stub_speed)
        return Session(engine.Engine(strip, a.positions, a.wave, a.guesses, vector=vector), chat.stops, engine.CLOCK), lambda: None
    return go


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True); p.add_argument("--packed"); p.add_argument("--wafer"); p.add_argument("--artifact"); p.add_argument("--mode", default="hw", choices=["hw"])
    p.add_argument("--positions", type=int, required=True, help="tokens of a conversation: what the program's pools hold")
    p.add_argument("--wave", type=int, default=6, help="positions of a prompt's wave"); p.add_argument("--guesses", type=int, default=7, help="guesses of a wave at most (0: none)")
    p.add_argument("--encoder", help="command of the image encoder's process (serve/encoder.py); without it, and without the encoder on the wafer, the service takes text only")
    p.add_argument("--stub", help="directory of transcripts to replay instead of using a CS-3"); p.add_argument("--stub-speed", type=float, default=4000, help="its tokens per second")
    p.add_argument("--port", type=int, default=8000); p.add_argument("--key-file"); p.add_argument("--max-tokens", type=int, default=8192, help="of a reply, if the request does not say")
    p.add_argument("--idle-release", type=float, default=1800, help="release the CS-3 after this many seconds without use (0: never)")
    p.add_argument("--max-hold", type=float, default=0, help="release it this many seconds after it was ready (0: no limit)")
    p.add_argument("--record", help="append every request's token ids to this file (tests/gate.py can judge them); its pictures go to the directory RECORD.images")
    a = p.parse_args()
    if not a.stub and not (a.packed and a.wafer and a.artifact): p.error("--packed, --wafer and --artifact, or --stub")
    if a.stub and not list(Path(a.stub).glob("*.json")): p.error(f"no transcripts (*.json) in {a.stub} (the launcher runs the server in its own directory: give an absolute path)")
    chat = Chat(a.model)
    service = TextService(chat, NAME, a.max_tokens, a.record)
    encoder = None
    if a.encoder or a.wafer and json.loads((Path(a.wafer) / "plan.json").read_text()).get("encoder"):
        worker = Worker(shlex.split(a.encoder)) if a.encoder else None
        if worker: worker.start()
        encoder = OnWafer(worker)
        images = service.images = Images(encoder, seen=keep(Path(a.record + ".images")) if a.record else None)
        chat.image = lambda part: images.add(of_part(part))
    key = Path(a.key_file).read_text().strip() if a.key_file else None
    sys.exit(serve(service, (open_stub if a.stub else open_wafer)(a, chat, service.images and service.images.vector, encoder), port=a.port, key=key, idle_release=a.idle_release, max_hold=a.max_hold))


if __name__ == "__main__": main()
