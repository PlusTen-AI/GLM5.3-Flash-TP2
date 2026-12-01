"""Chat side of the server: the checkpoint's chat template rendered as Hugging Face renders it (server/proto/render.py),
the rendered spans turned into ids (proto/tokens.py), plus what the HTTP front needs around it: the request's thinking
decision, message / tool normalisation as vLLM hands them to the template, incremental detokenising and a streaming
parser. Pure Python on the head node; the engine never sees text.

Client text can never become a control token (server.plain_specials, default on): every client string is marked
before rendering, and only the template's own text may hold added tokens; the text between two of them is one BPE run
as in Hugging Face, so a prompt without special-looking text gets the plain tokenizer's ids.

Efforts (the common mapping onto the template's three levels, Reasoning Effort: Low / High / Max): none / no_think /
enable_thinking false → thinking off; minimal, low → low; medium, high → high; xhigh, max or none named → max (the
template's default); anything else → 400. Each level has its [thinking] budget_<level> (0 = none). The template has no
off switch (vLLM leaves thinking on): off is the template's empty think block, <think></think>, closed right after the
generation prompt's open <think> — the form the template itself writes for a turn without reasoning — so the reply
starts in content.

Parser (vLLM's glm47 reasoning and tool parsers, vllm/parser/glm47_moe.py on its parser engine, on token ids so
text the model spells in pieces stays text; the call body is read as text, as vLLM reads it): the reply starts in
reasoning when the prompt ends with an open think marker; inside the thinking <think> is dropped, </think> switches to
content, and <tool_call> ends the thinking too (with tools offered it starts a call; without, it is content text);
in content </think> is dropped and <think> opens a new thinking block. The reasoning's trailing whitespace is dropped
where it ends. With tools offered, <tool_call> starts a call, emitted at </tool_call> (or where the reply is cut off,
with its closed arguments, as vLLM ends an open call): the name is the text before the first <arg_key> (stripped), the
arguments the closed <arg_key>k</arg_key><arg_value>v</arg_value> pairs (Parser._parse), typed by the tool's schema
(vLLM's coerce_to_schema_type) and dumped as JSON (ensure_ascii False); a call whose name is no offered tool is dropped
(vLLM validates the names). Content's whitespace before a call is dropped; text after a call is dropped once a call is
returned (else given at the end). Added tokens marked special never show in text; the end tokens (generation_config
eos) end the reply — the scheduler stops there."""
import json
import math
import os
import re
import uuid
from dataclasses import dataclass

import jinja2

import media
from proto import render as hr
from proto.tokens import SpanTokenizer

try:
    import qlog  # tools/qlog.py (the server puts tools/ on the path)
except ImportError:  # pragma: no cover — chat.py used on its own
    qlog = None

TemplateError = hr.TemplateError
EFFORTS = ("none", "no_think", "minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
LEVELS = ("low", "high", "max")  # the template's reasoning_effort values (anything else renders as max)
TEXT_PARTS = ("text", "input_text", "output_text")
MEDIA_PARTS = ("image_url", "image", "video_url", "video")  # (server/media.py; user messages)
BILLING_HEADER = "x-anthropic-billing-header"  # vLLM drops this line of system text (it changes every request)


def thinking_mode(body):
    """Thinking on/off and budget level from any of the request forms clients use, read in one place so the template
    and the parser see the same decision: reasoning_effort (OpenAI; as vLLM it overrides chat_template_kwargs'),
    chat_template_kwargs {enable_thinking (wins for on/off), reasoning_effort}, reasoning {enabled, effort}
    (OpenRouter style), think (Ollama style: bool or a level).
    Effort none / no_think turns thinking off wherever it comes from. Levels (the template's reasoning_effort and the
    [thinking] budget_* key): minimal / low → low, medium / high → high, xhigh / max / unset → max. Returns (enabled,
    level or None)."""
    kw = body.get("chat_template_kwargs") or {}
    if not isinstance(kw, dict):
        raise ValueError("chat_template_kwargs must be an object")
    r = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
    think = body.get("think")
    eff = next((v for v in (body.get("reasoning_effort"), kw.get("reasoning_effort"), r.get("effort"),
                            think if isinstance(think, str) else None) if v is not None), None)
    if eff is not None and (not isinstance(eff, str) or eff.lower() not in EFFORTS):
        raise ValueError(f"reasoning effort must be one of {', '.join(EFFORTS)}, got {eff!r}")
    eff = eff.lower() if eff is not None else None
    if "enable_thinking" in kw:
        en = kw["enable_thinking"] not in (False, 0, "false")
    elif r.get("enabled") is not None:
        en = bool(r["enabled"])
    elif isinstance(think, bool):
        en = think
    else:
        en = True
    if eff in ("none", "no_think"):
        en = False
    return en, (EFFORT_LEVEL.get(eff, "max") if en else None)


def normalize_tools(tools):
    """Tools as vLLM's request model dumps them: {"type": "function", "function": {name, description, parameters,
    strict / defer_loading when set}} (description / parameters null when absent, other keys dropped; a tool-level
    defer_loading moves into the function, where the template reads it)."""
    if tools is None:
        return None
    if not isinstance(tools, list) or not tools:
        raise ValueError("`tools` must not be an empty array. Either provide at least one tool or omit the field "
                         "entirely.")
    out = []
    for t in tools:
        f = (t or {}).get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise ValueError("each tool needs function.name")
        if f.get("parameters") is not None and not isinstance(f["parameters"], dict):
            raise ValueError("function.parameters must be an object")
        g = {"name": f["name"], "description": f.get("description"), "parameters": f.get("parameters")}
        for k in ("strict", "defer_loading"):
            v = f.get(k) if f.get(k) is not None else (t.get(k) if k == "defer_loading" else None)
            if v is not None:
                g[k] = v
        out.append({"type": "function", "function": g})
    return out


def _text(i, role, c, media_parts=None):
    """A message's content as vLLM's "string" content format gives it to this template: text parts joined by "\\n".
    With image / video parts (user messages; collected in media_parts in authored order) the content stays a list of
    parts as upstream's renderer reads it (rust glm5_next encoding.rs visible_text: the parts in order, no separator;
    the template writes the placeholders)."""
    if c is None:
        return ""
    if isinstance(c, str):
        c = [c]
    if not isinstance(c, list):
        raise ValueError(f"messages[{i}].content must be a string or an array of content parts")
    texts, parts = [], []
    for p in c:
        if isinstance(p, dict) and p.get("type") in MEDIA_PARTS and media_parts is not None:
            if role != "user":
                raise ValueError(f"messages[{i}]: image / video parts are read in user messages only")
            media_parts.append(p)
            parts.append({"type": p["type"]})
            continue
        if isinstance(p, str):
            t = p
        elif isinstance(p, dict) and p.get("type", "text") in TEXT_PARTS + ("refusal",):
            t = p.get("refusal" if p.get("type") == "refusal" else "text")
            if t is None:
                continue
            if not isinstance(t, str):
                raise ValueError(f"messages[{i}]: text parts need a string")
        else:
            kind = p.get("type") if isinstance(p, dict) else type(p).__name__
            raise ValueError(f"messages[{i}]: unsupported content part type {kind!r}")
        if role == "system" and t.startswith(BILLING_HEADER):
            t = t.partition("\n")[2]
            if not t:
                continue
        texts.append(t)
        parts.append({"type": "text", "text": t})
    if len(parts) != len(texts):
        return parts
    return "\n".join(texts)


class Messages(list):
    """normalize_messages' result: the conversation, and its image / video parts in authored order (.media)"""
    media = ()


class Prompt(list):
    """Prompt token ids with their media (media.Plan: the feature rows and the patch bytes) — the scheduler reads
    .media; slices are plain lists, `+` keeps it (a forced tool-call prefix)."""
    media = None

    def __add__(self, other):
        p = Prompt(list.__add__(self, other))
        p.media = self.media
        return p


def _tool_calls(i, calls):
    """Assistant tool_calls as vLLM gives them to the template: arguments parsed from their JSON string into an object
    (empty, invalid or not an object → {})."""
    out = []
    for tc in calls:
        if not isinstance(tc, dict):
            raise ValueError("assistant tool_calls entries must be objects.")
        f = tc.get("function")
        if tc.get("type", "function") != "function" or not isinstance(f, dict):
            raise ValueError("chat completions only support assistant tool_calls of type 'function'.")
        if not isinstance(f.get("name"), str):
            raise ValueError(f"messages[{i}].tool_calls: each call needs function.name")
        a = f.get("arguments")
        if not a:
            a = {}
        elif isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                a = {}
        if not isinstance(a, dict):
            a = {}
        out.append(dict(tc, function=dict(f, arguments=a)))
    return out


def normalize_messages(messages):
    """OpenAI chat messages → the conversation vLLM renders: content as one string, reasoning_content folded into
    reasoning (both set), tool-call arguments as objects; "developer" messages become system ones and, when any is
    sent, all system messages are merged into one at the front ("\\n\\n" between them) — vLLM's rule for a template
    that does not name the developer role. Image / video parts of user messages → .media (the content keeps them)."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out, dev, mp = Messages(), False, []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise ValueError(f"messages[{i}] must be an object with a role")
        role = m["role"]
        c = m.get("content")
        if role == "assistant" and isinstance(m.get("refusal"), str) and m["refusal"] and not c:
            c = [{"type": "refusal", "refusal": m["refusal"]}]
        n = {"role": role, "content": _text(i, role, c, mp)}
        if role == "assistant":
            rs = m.get("reasoning") if m.get("reasoning") is not None else m.get("reasoning_content")
            if rs is not None:
                if not isinstance(rs, str):
                    raise ValueError(f"messages[{i}].reasoning must be a string")
                n["reasoning"] = n["reasoning_content"] = rs
            if m.get("tool_calls"):
                if not isinstance(m["tool_calls"], list):
                    raise ValueError(f"messages[{i}].tool_calls must be an array")
                n["tool_calls"] = _tool_calls(i, m["tool_calls"])
        elif role == "tool" and m.get("tool_call_id") is not None:
            n["tool_call_id"] = m["tool_call_id"]
        if isinstance(m.get("name"), str):
            n["name"] = m["name"]
        if role == "developer":
            n["role"], dev = "system", True
        out.append(n)
    if dev and any(m["role"] == "system" for m in out[1:]):
        sysc = [m["content"] for m in out if m["role"] == "system" and m["content"]]
        out = Messages([{"role": "system", "content": "\n\n".join(sysc)}] + [m for m in out if m["role"] != "system"])
    out.media = tuple(mp)
    return out


@dataclass(frozen=True)
class MRendered(hr.Rendered):
    """A render with image / video parts: encode_chat expands their placeholders (server/media.py)."""
    media: tuple = ()


class Chat:
    def __init__(self, model_dir, plain_specials=True):
        self.seg = SpanTokenizer(model_dir)
        self.model_dir, self._media = model_dir, None
        self.tok = self.seg.full  # all added tokens (ids ↔ text)
        self.plain = plain_specials
        if not (hr.THINK and hr.THINK_END and hr.CALL and hr.CALL_END):
            raise NotImplementedError("MODEL: server/proto/render.py — the template's think / tool-call markers")
        if not os.path.exists(hr.TEMPLATE):
            raise NotImplementedError(f"MODEL: the checkpoint's chat template at {hr.TEMPLATE}")
        self.template = hr.load_template()
        own = os.path.join(model_dir, "chat_template.jinja")
        if qlog and os.path.exists(own):  # the served template is the repo's copy; say so if the checkpoint differs
            with open(own, encoding="utf-8") as f, open(hr.TEMPLATE, encoding="utf-8") as g:
                if f.read() != g.read().split("\n", 1)[1]:  # (the repo copy's first line names its license)
                    qlog.warn("chat", f"{own} differs from server/proto/chat_template.jinja (serving the latter)")
        a = self.seg.added
        names = [hr.THINK, hr.THINK_END, hr.CALLS, hr.CALLS_END, hr.CALL, hr.CALL_END, *hr.GRAMMAR]
        self.ids = {s: a[s] for s in names if s}
        self.think, self.think_end = a[hr.THINK], a[hr.THINK_END]
        self.calls = a[hr.CALLS] if hr.CALLS else None
        self.calls_end = a[hr.CALLS_END] if hr.CALLS_END else None
        self.call, self.call_end = a[hr.CALL], a[hr.CALL_END]
        self.markers = set(self.ids.values())
        self.msg_start = {a[s] for s in hr.MSG_STARTS}  # tokens that open a message (P146's last-message checkpoint)
        with open(os.path.join(model_dir, "generation_config.json")) as f:
            gc = json.load(f)
        eos = gc.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])
        # server defaults = generation_config (vLLM: request → these → OpenAI defaults)
        self.defaults = {"temperature": gc.get("temperature", 1.0), "top_k": gc.get("top_k", -1),
                         "top_p": gc.get("top_p", 1.0)}

    def template_vars(self, thinking, level):
        """The thinking decision as the template's variables: reasoning_effort = the level (low / high / max). Off has
        no variable (the template has no off switch; render closes the think block) and renders the template's
        default header, Max, so turning thinking off and on keeps the prompt's start (prefix reuse)."""
        return {"reasoning_effort": level} if thinking and level in LEVELS else {}

    def render(self, messages, tools=None, thinking=True, level="max", kwargs=None, add_generation_prompt=True):
        """→ proto.render.Rendered (.spans, .text, .reasoning: the reply starts inside the thinking — the parser's and
        the scheduler's thinking state). kwargs: the client's chat_template_kwargs (render.KWARGS pass through;
        enable_thinking / reasoning_effort are already decided in thinking). Thinking off: the generation prompt's
        open <think> is closed at once (template text), <think></think> as the template writes a turn without
        reasoning, so the reply starts in content."""
        mp = getattr(messages, "media", ())
        if mp:
            rd = self._render_media(messages, tools, self.template_vars(thinking, level), kwargs, add_generation_prompt)
        else:
            rd = hr.render(self.template, messages, tools, self.template_vars(thinking, level), kwargs,
                           add_generation_prompt, self.plain)
        if not thinking and add_generation_prompt and rd.reasoning:
            sp = rd.spans
            if sp and not sp[-1][0]:
                sp = sp[:-1] + ((False, sp[-1][1] + hr.THINK_END),)
            else:
                sp = sp + ((False, hr.THINK_END),)
            rd = hr.Rendered(sp, False)
        return MRendered(rd.spans, rd.reasoning, tuple(mp)) if mp else rd

    def _render_media(self, messages, tools, tvars, kwargs, add_generation_prompt):
        """hr.render for a conversation whose user content is a list of parts (images / video): the text parts are
        marked as client text as a string content is, the media parts are left to the template (emit_image /
        emit_video write the placeholders as template text)."""
        if not self.plain:
            return hr.render(self.template, messages, tools, tvars, kwargs, add_generation_prompt, False)
        kw = {k: v for k, v in (kwargs or {}).items() if k in hr.KWARGS}
        o, c = hr._pick_marks(messages, tools)
        mk = hr._Marker(o, c)
        msgs = []
        for m in messages:
            x = mk.message(m)
            if isinstance(m.get("content"), list):
                x["content"] = [dict(p, text=mk.s(p["text"])) if p.get("type") == "text" else p for p in m["content"]]
            msgs.append(x)
        tl = [mk.tool(t) for t in tools] if tools else tools
        try:
            text = self.template.render(messages=msgs, tools=tl, add_generation_prompt=add_generation_prompt,
                                        **(tvars or {}), **kw)
        except jinja2.exceptions.TemplateError as e:
            raise TemplateError(str(e)) from e
        except (TypeError, KeyError, AttributeError, ValueError) as e:
            raise TemplateError(f"the chat template cannot render this conversation: {e}") from e
        spans = hr._split(text, o, c)
        return hr.Rendered(spans, hr._opens_thinking(spans))

    def encode_chat(self, rendered):
        ids = self.seg.encode_spans(rendered.spans)
        mp = getattr(rendered, "media", ())
        if not mp:
            return ids
        # images / video: fetched, decoded and preprocessed (server/media.py, smg's rules), the placeholders expanded;
        # the scheduler feeds the tower's embeddings into those rows (media.feed)
        if self._media is None:
            self._media = media.Media(self.model_dir)
        items = self._media.items(list(mp))
        ex, spans = self._media.expand(ids, items, self.encode)
        p = Prompt(ex)
        p.media = media.Plan(items, spans)
        return p

    def force_ids(self, named=None):
        """tool_choice forcing: required — <tool_call> (the template writes no block marker around the calls);
        named — and the name's own BPE run (the template writes the name between <tool_call> and <arg_key> /
        </tool_call>, two added tokens, so its ids are the name's text encoded alone — what the model writes)."""
        ids = [x for x in (self.calls, self.call) if x is not None]
        return ids + (self.seg.encode_text(named) if named else [])

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): the tokenizer with its added tokens, as vLLM."""
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


class Detok:
    """Incremental detokeniser (vLLM's prefix/read offsets): each step decodes only a short window, so a long answer
    costs O(n); an unfinished UTF-8 sequence (replacement character at the end) is held back until it completes.
    skip: drop special tokens (vLLM's skip_special_tokens: markers the tokenizer does not mark special stay)."""

    def __init__(self, chat, skip=True):
        self.chat, self.skip, self.ids, self.pre, self.read = chat, skip, [], 0, 0

    def _d(self, ids):
        return self.chat.decode(ids, self.skip)

    def add(self, ids):
        self.ids += ids
        head = self._d(self.ids[self.pre:self.read])
        txt = self._d(self.ids[self.pre:])
        if len(txt) <= len(head) or txt.endswith("�"):
            return ""
        self.pre, self.read = self.read, len(self.ids)
        return txt[len(head):]

    def flush(self):
        head = self._d(self.ids[self.pre:self.read])
        txt = self._d(self.ids[self.pre:])
        self.ids, self.pre, self.read = [], 0, 0
        return txt[len(head):]


# ---- tool calls: vLLM's glm47 grammar and argument typing (vllm/parser/glm47_moe.py, vllm/tool_parsers/utils.py) ----
ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END = hr.GRAMMAR
# upstream matches r"\s*<arg_value>" with the `regex` module, whose \s is Unicode White_Space (stdlib re's \s also
# takes U+001C–U+001F): the same set spelled out
_VALUE_START = re.compile("[\t\n\x0b\x0c\r \x85\xa0  -     　]*" +
                          re.escape(ARG_VALUE))
_TYPE_ALIASES = {"str": "string", "text": "string", "varchar": "string", "char": "string", "enum": "string",
                 "int": "integer", "int32": "integer", "int64": "integer", "uint": "integer", "uint32": "integer",
                 "uint64": "integer", "long": "integer", "short": "integer", "unsigned": "integer", "float": "number",
                 "float32": "number", "float64": "number", "double": "number", "bool": "boolean", "dict": "object",
                 "arr": "array", "list": "array", "sequence": "array"}


def call_args(text):
    """A call's argument text → {key: raw value} from its closed pairs, in order (a repeated key: the last value, at
    the first one's place). A key runs from <arg_key> to the first </arg_key> followed by (whitespace and)
    <arg_value>, its value to the next </arg_value>; text between pairs is ignored; an open last pair is left out.
    (glm47 _find_arg / _closed_args / _glm47_parse_args with partial false.)"""
    out, pos = {}, 0
    while True:
        s = text.find(ARG_KEY, pos)
        if s < 0:
            return out
        ks = s + len(ARG_KEY)
        ke, vs = text.find(ARG_KEY_END, ks), -1
        while ke >= 0:
            m = _VALUE_START.match(text, ke + len(ARG_KEY_END))
            if m:
                vs = m.end()
                break
            ke = text.find(ARG_KEY_END, ke + 1)
        if vs < 0:  # the first <arg_key> from pos has no end: no later one has either
            return out
        ve = text.find(ARG_VALUE_END, vs)
        if ve < 0:
            return out
        out[text[ks:ke].strip()] = text[vs:ve]
        pos = ve + len(ARG_VALUE_END)


def _finite(x):
    try:
        json.dumps(x, allow_nan=False)
        return True
    except (ValueError, TypeError):
        return False


def schema_types(schema):
    """extract_types_from_schema: the JSON types a schema allows (type, enum values' types, anyOf / oneOf / allOf);
    ["string"] when it names none."""
    if not isinstance(schema, dict):
        return ["string"]
    types = set()
    t = schema.get("type") if "type" in schema else None
    if isinstance(t, str):
        types.add(t)
    elif isinstance(t, list):
        types.update(x for x in t if isinstance(x, str))
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        for v in schema["enum"]:
            types.add("null" if v is None else "boolean" if isinstance(v, bool) else "integer" if isinstance(v, int)
                      else "number" if isinstance(v, float) else "string" if isinstance(v, str) else "array"
                      if isinstance(v, list) else "object" if isinstance(v, dict) else None)
        types.discard(None)
    for k in ("anyOf", "oneOf", "allOf"):
        if isinstance(schema.get(k), list):
            for c in schema[k]:
                types.update(schema_types(c))
    return list(types) if types else ["string"]


def coerce(value, types):
    """coerce_to_schema_type: a raw value as the first type that takes it (null > integer > number > boolean > object
    > array > string), else as JSON, else the string."""
    norm = {_TYPE_ALIASES.get(k, k) for t in types for k in [t.strip().lower()]}
    for c in ("null", "integer", "number", "boolean", "object", "array", "string"):
        if c not in norm:
            continue
        if c == "null":
            if value.lower() == "null":
                return None
        elif c == "string":
            return value
        elif c == "integer":
            try:
                return int(value)
            except (ValueError, TypeError):
                pass
        elif c == "number":
            try:
                return int(value)
            except (ValueError, TypeError):
                pass
            try:
                v = float(value)
            except (ValueError, TypeError):
                continue
            if math.isfinite(v):
                return v if v != int(v) else int(v)
        elif c == "boolean":
            low = value.lower().strip()
            if low in ("true", "1"):
                return True
            if low in ("false", "0"):
                return False
        else:  # object, array
            try:
                v = json.loads(value)
            except ValueError:
                continue
            if _finite(v):
                return v
    try:
        v = json.loads(value)
    except ValueError:
        return value
    return v if _finite(v) else value


def typed_args(args, parameters):
    """The raw values typed by the tool's parameter schema (properties without a schema, or no schema: strings)."""
    props = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
    if not props or not isinstance(props, dict):
        return args
    for k, v in args.items():
        if isinstance(props.get(k), dict):
            args[k] = coerce(v, schema_types(props[k]))
    return args


class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). thinking: the reply starts in reasoning (Rendered.reasoning); tools: the request's tool list
    (None: tool calls stay text); suppress: tool_choice "none" (a call the model writes anyway is dropped, the text
    around it kept); max_calls: parallel_tool_calls false / named → the first call only (vLLM keeps the first)."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.schemas = {}  # name → function (the first tool of a name, as vLLM looks them up)
        for t in self.tools or ():
            self.schemas.setdefault(t["function"]["name"], t["function"])
        self.state = "reasoning" if thinking else "content"
        self.det = Detok(chat)
        self.body, self.ncall, self.max_calls = [], 0, max_calls
        # content's whitespace waits while a call may follow (vLLM strips content when calls are returned): cws =
        # the held whitespace (trailing, or all of it while there was nothing else), after = content after a call
        # started (dropped once a call is returned, else given at the end); rws = reasoning's trailing whitespace
        self.hold = self.tools is not None and not self.suppress
        self.cws = self.after = self.rws = ""
        self.nonws = self.started = False

    def _emit(self, ev, kind, txt):
        if txt:
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _text(self, ev, txt):
        if not txt:
            return
        if self.state == "reasoning":
            buf = self.rws + txt
            keep = buf.rstrip()
            self.rws = buf[len(keep):]
            self._emit(ev, "reasoning", keep)
        elif not self.hold:
            self._emit(ev, "content", txt)
        elif self.started:
            self.after += txt
        else:
            buf = self.cws + txt
            if not self.nonws and not buf.strip():
                self.cws = buf
                return
            self.nonws = True
            keep = buf.rstrip()
            self.cws = buf[len(keep):]
            self._emit(ev, "content", keep)

    def _switch(self, ev, state):
        """the detokeniser's rest to the current kind, then the new state (the reasoning's held whitespace goes)"""
        self._text(ev, self.det.flush())
        if self.state == "reasoning" or state == "reasoning":
            self.rws = ""
        self.state = state

    def _parse(self, body):
        """One call's ids (between <tool_call> and </tool_call>) → (name, arguments dict), or None when its name is
        no offered tool (vLLM drops such a call). The body is read as text (special tokens dropped), as vLLM reads it."""
        text = self.c.decode(body)
        i = text.find(ARG_KEY)
        name = (text if i < 0 else text[:i]).strip()
        f = self.schemas.get(name) if name else None
        if f is None:
            return None
        return name, typed_args(call_args(text[i:]) if i >= 0 else {}, f.get("parameters"))

    def _call(self, ev):
        body, self.body = self.body, []
        self.state = "content"
        if self.suppress:
            return
        p = self._parse(body)
        if p is None:
            if qlog:
                qlog.warn("parse", "tool call dropped (its name is no offered tool)")
            return
        if self.max_calls is not None and self.ncall >= self.max_calls:
            return
        call = {"id": f"chatcmpl-tool-{uuid.uuid4().hex}", "type": "function",
                "function": {"name": p[0], "arguments": json.dumps(p[1], ensure_ascii=False)}}
        ev.append(("tool_delta", {"index": self.ncall, "id": call["id"], "type": "function",
                                  "function": dict(call["function"])}))
        ev.append(("tool", call))
        self.ncall += 1

    def feed(self, ids, final=False):
        c, ev = self.c, []
        for t in ids:
            st = self.state
            if st == "call":
                if t == c.call_end:
                    self._call(ev)
                else:
                    self.body.append(t)
            elif t == c.think:  # opens a thinking block (again); inside one, dropped
                if st == "content":
                    self._switch(ev, "reasoning")
            elif t == c.think_end:  # closes the thinking; in content, dropped
                if st == "reasoning":
                    self._switch(ev, "content")
            elif t == c.call and (self.tools is not None or st == "reasoning"):
                if self.tools is None:  # ends the thinking, stays text
                    self._switch(ev, "content")
                    self._text(ev, self.det.add([t]))
                    continue
                self._switch(ev, "content")
                if self.hold and not self.started:
                    self.after, self.cws, self.started = self.cws, "", True
                self.state = "call"
            else:
                self._text(ev, self.det.add([t]))
        if final:
            if self.state == "call":  # cut off inside a call: vLLM ends it there (its closed arguments)
                self._call(ev)
            self._text(ev, self.det.flush())
            if self.hold and not self.ncall:
                self._emit(ev, "content", self.cws + self.after)
                self.cws = self.after = ""
        return ev
