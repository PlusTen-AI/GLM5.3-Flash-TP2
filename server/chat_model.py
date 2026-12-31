"""The model's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): GLM-5.3-Flash's template
markers and efforts — the common glm47 protocol, server/proto/glm47.py — and this engine's reply parser (Parser
below: glm47's reading with three tool-call rules of its own; the common module stays as common-1.6.22 has it).
Stdlib only.

Parser — what differs from glm47.Parser (vLLM's glm47 reasoning / tool parsers, vllm/parser/glm47_moe.py). The order
(12-23): the official parser's behaviour (vLLM glm47, zai's recipe) where it has one; ours only where following it
runs a call with a broken argument (or a cut call):
- The argument delimiters are token ids, as <tool_call> / </tool_call> / <think> / </think> already were in vLLM.
  <arg_key>, </arg_key>, <arg_value>, </arg_value> are added tokens (tokenizer.json 154847-154850); vLLM finds them in
  the decoded body text, so a value holding their characters as plain text (the model writing a GLM parser, a
  template, docs about the format) ended at that "</arg_value>" and the call ran with the file cut. Here such text is
  the value's. The pairs are read as vLLM's call_args reads them, one token where it finds one string: a key from
  <arg_key> to its </arg_key> and <arg_value> (whitespace between), its value to the next </arg_value> (other argument
  tokens inside a value are its text, as vLLM), text between pairs ignored, a repeated key's last value at its first
  place.
- A body vLLM would run with an argument lost, cut or empty is not run: the reply gives no calls and its text as the
  model wrote it — each call's tags included — is the content, finish "stop" (as vLLM's JSON parsers give a reply they
  cannot read). That is: a pair left open at </tool_call> (the last </arg_value> left out: vLLM drops that key; the
  <arg_value> left out: vLLM gives {}), a </arg_key> not followed by <arg_value>, an argument token inside a key, and
  a stray </arg_key> / <arg_value> / </arg_value> between pairs (a key or a value lost, or a value cut at a
  </arg_value> token inside it). No repair: vLLM and SGLang repair none of the reported slips (gefix.md).
- A call left open where the reply ends (max_tokens: finish "length", or an end token before </tool_call>) drops every
  call of that reply; content is the text before the calls, without markup; the finish stays (muse-inference
  serving/tool_parsers/atem.py detect_and_parse, the DeepSeek-V4.1 1.0.10 / Mistral 5 Nano 1.1.3 rule). vLLM ran the
  open call with its closed pairs — {} or a part of the arguments. Calls are therefore held until the reply ends and
  given there (a stream gets each call's one tool_calls delta at the end).
Everything else as vLLM: a call naming a tool the request did not offer is dropped (validate_tool_names; the name
glued to a key — <arg_key> left out — is such a name), here with a warning that names it. History calls' arguments
that are not a JSON object render as {} (the pinned frame's chat._tool_calls, as vLLM's chat_message.py; without its
warning — a log line only, not worth overriding the frame)."""
import json

from proto import glm47
from proto.glm47 import (CALL, CALL_END, CALLS, CALLS_END, EFFORT_DEFAULT, EFFORT_LEVEL, GRAMMAR,  # noqa: F401
                         KNOWN_ROLES, KWARGS, LEVELS, MSG_STARTS, OFF_CLOSES_THINK, THINK, THINK_END,
                         prepare_message, template_vars, tool_kwargs, typed_args)
from proto.stream import add_call, qlog

ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END = GRAMMAR
_WS = "\t\n\x0b\x0c\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029" \
      "\u202f\u205f\u3000"  # glm47 _VALUE_START's set (Unicode White_Space, the `regex` module's \s)


def _warn(msg, tag="parse"):
    if qlog:
        qlog.warn(tag, msg)


class Parser(glm47.Parser):
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call) — glm47.Parser's flow (thinking, content, <tool_call> from either), with the rules above."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        super().__init__(chat, thinking, tools, suppress, max_calls)
        ids = chat.ids
        self.delim = {ids[ARG_KEY]: ARG_KEY, ids[ARG_KEY_END]: ARG_KEY_END, ids[ARG_VALUE]: ARG_VALUE,
                      ids[ARG_VALUE_END]: ARG_VALUE_END}
        self.calls = []  # (name, args) of the closed calls, given when the reply ends
        self.raws = []   # (where in self.after the call stood, its text as written) — the content of a broken reply
        self.broken = False

    def _segments(self, body):
        """a call's ids → [(delimiter or None, text)]: the text runs between argument tokens decoded on their own"""
        out, run = [], []
        for t in body:
            k = self.delim.get(t)
            if k is None:
                run.append(t)
                continue
            if run:
                out.append((None, self.c.decode(run)))
                run = []
            out.append((k, k))
        if run:
            out.append((None, self.c.decode(run)))
        return out

    def _parse(self, seg):
        """One call's segments (between <tool_call> and </tool_call>) → (name, arguments dict); None: a body vLLM
        would run with an argument lost, cut or empty (module doc). The name: the text before the first <arg_key>,
        stripped (vLLM's)."""
        i = next((j for j, (k, _) in enumerate(seg) if k == ARG_KEY), len(seg))
        name = "".join(v for _, v in seg[:i]).strip()
        out, state, key = {}, "idle", ""
        for k, v in seg[i:]:
            if state == "idle":  # (text between pairs: ignored, as vLLM)
                if k == ARG_KEY:
                    state, key = "key", ""
                elif k is not None:  # a stray </arg_key> / <arg_value> / </arg_value>: a key or a value lost or cut
                    return None
            elif state == "key":  # to its </arg_key>
                if k == ARG_KEY_END:
                    state = "afterkey"
                elif k is None:
                    key += v
                else:  # vLLM: the key runs on over the tokens — that argument lost
                    return None
            elif state == "afterkey":  # (whitespace and) <arg_value>
                if k == ARG_VALUE:
                    state, val = "value", ""
                elif k is not None or v.strip(_WS):  # vLLM: the key runs on to a later </arg_key> — or {}
                    return None
            else:  # value: to the next </arg_value> (other argument tokens are its text, as vLLM)
                if k == ARG_VALUE_END:
                    out[key.strip()] = val
                    state = "idle"
                else:
                    val += v
        if state != "idle":  # a pair left open at </tool_call>: vLLM leaves that key out ({} when it is the only one)
            return None
        return name, out

    def _call(self, ev):
        """</tool_call>: the call parsed and held (given at the end)"""
        body, self.body = self.body, []
        self.state = "content"
        if self.suppress:
            return
        seg = self._segments(body)
        self.raws.append((len(self.after), CALL + "".join(v for _, v in seg) + CALL_END))
        p = self._parse(seg)
        if p is None:
            if not self.broken:
                _warn("a tool call vLLM would run with an argument lost or cut: the reply's calls not run, its text "
                      "given as content")
            self.broken = True
            return
        name, args = p
        f = self.schemas.get(name) if name else None
        if f is None:  # (vLLM validates the names)
            _warn(f"tool call to {name!r} dropped: the request declares no such tool")
            return
        self.calls.append((name, typed_args(args, f.get("parameters"))))

    def feed(self, ids, final=False):
        if not final:
            return super().feed(ids)
        ev = super().feed(ids)
        if self.state == "call":  # left open where the reply ended: every call of the reply dropped
            n = len(self.calls)
            _warn(f"the reply ended inside a tool call ({final}): it and {n} closed call(s) dropped")
            self.state, self.body, self.calls = "content", [], []
            self._text(ev, self.det.flush())
            self.cws = self.after = ""
            return ev
        self._text(ev, self.det.flush())
        if self.broken:  # the reply as written: the text around the calls and each call's own text
            out, at = [], 0
            for i, raw in self.raws:
                out += [self.after[at:i], raw]
                at = i
            self._emit(ev, "content", self.cws + "".join(out) + self.after[at:])
            self.cws = self.after = ""
            return ev
        for name, args in self.calls:
            if self.max_calls is not None and self.ncall >= self.max_calls:
                break
            add_call(ev, self.ncall, name, args)
            self.ncall += 1
        if self.hold and not self.ncall:
            self._emit(ev, "content", self.cws + self.after)
        self.cws = self.after = ""
        return ev


# ---- response_format (this engine's server/grammar.py override: grammar.JsonGuide) --------------------------------
def grammar_vocab(chat):
    """xgrammar's raw vocabulary for GLM's byte-level BPE tokenizer.json — each id's bytes (a piece as GPT-2's
    bytes_to_unicode maps it back), every added token (<think>, </think>, <|user|>, the end tokens …) bytes no text
    has (0xff + its id), so the JSON grammar never takes one — and the end ids (generation_config eos: the grammar's
    end). The common proto/tokens.byte_level_vocab of later common tags, here as the pinned common-1.6.22 has none."""
    if getattr(chat, "_gvocab", None) is None:
        import os
        with open(os.path.join(chat.model_dir, "tokenizer.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        dec = cfg.get("decoder") or {}
        kinds = {dec.get("type")} | {d.get("type") for d in dec.get("decoders") or ()}
        if "ByteLevel" not in kinds:
            raise ValueError(f"tokenizer.json: decoder {sorted(k for k in kinds if k)}, not byte-level BPE")
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
            list(range(ord("®"), ord("ÿ") + 1))
        cs, n = list(bs), 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        byte = {chr(u): b for b, u in zip(bs, cs)}
        added = {t["id"] for t in cfg.get("added_tokens", [])}
        out = [b""] * (max([*cfg["model"]["vocab"].values(), *added]) + 1)
        for piece, i in cfg["model"]["vocab"].items():
            if i not in added:
                try:
                    out[i] = bytes(byte[ch] for ch in piece)
                except KeyError:  # (a piece outside the byte alphabet: its own text)
                    out[i] = piece.encode()
        for i in added:
            out[i] = b"\xff" + str(i).encode()
        chat._gvocab = out
    return chat._gvocab, sorted(chat.eos)
