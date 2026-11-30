"""OpenAI Responses API (`POST /v1/responses`) on top of the chat path: text in, text out, greedy.

A Responses request becomes chat messages, then runs exactly like /v1/chat/completions (same scheduler,
same resident conversation reuse); only the request and response shapes differ.

Request fields used:
    input                   a string (one user message) or a list of items: {"role", "content"} or
                            {"type": "message", ...}; content is a string or a list of
                            {"type": "input_text" | "output_text" | "text", "text"}
    instructions            a system message placed first (not carried over by previous_response_id,
                            as in OpenAI's API)
    previous_response_id    continue a stored response's conversation (input appended to it); the
                            server keeps the last STORE_MAX responses in memory unless "store": false
    max_output_tokens, stream, chat_template_kwargs, stop (an extension)
Rejected: tools, and non-text input items. Sampling fields are ignored, as on the chat endpoint.

Streaming sends the Responses event sequence as SSE (`event: <type>` + `data: <json>`):
response.created, response.output_item.added, response.content_part.added, response.output_text.delta...,
response.output_text.done, response.content_part.done, response.output_item.done, then
response.completed (or response.incomplete / response.failed).
"""
import threading
import time
import uuid
from collections import OrderedDict

STORE_MAX = 256
TEXT_PARTS = ("input_text", "output_text", "text")


class ResponsesError(ValueError):
    pass


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type", "text") not in TEXT_PARTS or \
                    not isinstance(part.get("text"), str):
                raise ResponsesError("only text input parts are supported")
            parts.append(part["text"])
        return "".join(parts)
    raise ResponsesError("content must be a string or a list of text parts")


class ResponsesAdapter:
    def __init__(self, store_max=STORE_MAX):
        self.store_max = store_max
        self._store = OrderedDict()             # response id -> its conversation (messages, reply included)
        self._lock = threading.Lock()

    def chat_body(self, body):
        """The equivalent /v1/chat/completions body, plus the conversation without the reply."""
        if not isinstance(body, dict):
            raise ResponsesError("body must be a JSON object")
        if body.get("tools"):
            raise ResponsesError("tools are not supported yet (no tool-call parser)")
        messages = []
        prev = body.get("previous_response_id")
        if prev is not None:
            with self._lock:
                if prev not in self._store:
                    raise ResponsesError(f"previous_response_id {prev!r} is not stored on this server")
                messages = [m for m in self._store[prev] if m["role"] != "system"]
        raw = body.get("input")
        if isinstance(raw, str):
            messages.append(dict(role="user", content=raw))
        elif isinstance(raw, list) and raw:
            for item in raw:
                if not isinstance(item, dict) or item.get("type", "message") != "message":
                    raise ResponsesError("input items must be messages (no tool or file items)")
                role = item.get("role")
                if role not in ("system", "developer", "user", "assistant"):
                    raise ResponsesError(f"unsupported input role {role!r}")
                messages.append(dict(role="system" if role == "developer" else role, content=_text(item.get("content"))))
        else:
            raise ResponsesError("input must be a string or a non-empty list of messages")
        if isinstance(body.get("instructions"), str) and body["instructions"]:
            messages.insert(0, dict(role="system", content=body["instructions"]))
        chat = dict(messages=messages, stream=bool(body.get("stream", False)))
        for src, dst in (("max_output_tokens", "max_tokens"), ("stop", "stop"),
                         ("chat_template_kwargs", "chat_template_kwargs")):
            if body.get(src) is not None:
                chat[dst] = body[src]
        for k in ("temperature", "top_p", "seed"):
            if k in body:
                chat[k] = body[k]
        return chat, messages

    def remember(self, response_id, messages, text):
        with self._lock:
            self._store[response_id] = messages + [dict(role="assistant", content=text)]
            while len(self._store) > self.store_max:
                self._store.popitem(last=False)


def new_ids():
    return "resp_" + uuid.uuid4().hex[:24], "msg_" + uuid.uuid4().hex[:24]


def message_item(item_id, text, status):
    return dict(id=item_id, type="message", role="assistant", status=status,
                content=[dict(type="output_text", text=text, annotations=[])])


def response_object(response_id, item_id, model, created, text, info=None, status="in_progress", extra=None):
    """The response resource; `info` is the scheduler's done info (usage, finish_reason)."""
    obj = dict(id=response_id, object="response", created_at=created, model=model, status=status,
               output=[] if info is None else [message_item(item_id, text, "completed")],
               incomplete_details=None, error=None, parallel_tool_calls=False, tools=[], text=dict(format=dict(type="text")))
    if info is not None:
        u = info["usage"]
        obj["usage"] = dict(input_tokens=u["prompt_tokens"],
                            input_tokens_details=dict(cached_tokens=u["prompt_tokens_details"]["cached_tokens"]),
                            output_tokens=u["completion_tokens"], output_tokens_details=dict(reasoning_tokens=0),
                            total_tokens=u["total_tokens"])
        if info["finish_reason"] == "length":
            obj["status"], obj["incomplete_details"] = "incomplete", dict(reason="max_output_tokens")
        elif info["finish_reason"] == "error":
            obj["status"], obj["error"] = "failed", dict(code="server_error", message=info.get("error", "device error"))
        else:
            obj["status"] = "completed"
    if extra:
        obj.update(extra)
    return obj


class EventStream:
    """The Responses streaming events of one response, numbered in order."""

    def __init__(self, response_id, item_id, model):
        self.rid, self.iid, self.model = response_id, item_id, model
        self.created = int(time.time())
        self.seq = 0
        self.text = []

    def _ev(self, kind, **fields):
        self.seq += 1
        return kind, dict(type=kind, sequence_number=self.seq, **fields)

    def start(self, extra=None):
        return [self._ev("response.created", response=response_object(self.rid, self.iid, self.model, self.created,
                                                                      "", extra=extra)),
                self._ev("response.output_item.added", output_index=0,
                         item=dict(id=self.iid, type="message", role="assistant", status="in_progress", content=[])),
                self._ev("response.content_part.added", item_id=self.iid, output_index=0, content_index=0,
                         part=dict(type="output_text", text="", annotations=[]))]

    def delta(self, text):
        self.text.append(text)
        return [self._ev("response.output_text.delta", item_id=self.iid, output_index=0, content_index=0, delta=text)]

    def finish(self, info, extra=None):
        text = "".join(self.text)
        resp = response_object(self.rid, self.iid, self.model, self.created, text, info, extra=extra)
        final = {"completed": "response.completed", "incomplete": "response.incomplete"}.get(resp["status"],
                                                                                          "response.failed")
        return [self._ev("response.output_text.done", item_id=self.iid, output_index=0, content_index=0, text=text),
                self._ev("response.content_part.done", item_id=self.iid, output_index=0, content_index=0,
                         part=dict(type="output_text", text=text, annotations=[])),
                self._ev("response.output_item.done", output_index=0, item=message_item(self.iid, text, "completed")),
                self._ev(final, response=resp)]
