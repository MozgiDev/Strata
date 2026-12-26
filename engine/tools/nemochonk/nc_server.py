"""nc_server.py - a small OpenAI-compatible server for NemoChonk-Nano (Mistral 5 Nano preview) on the nemochonk engine.

It starts the engine (strata-nc.exe --serve) and speaks its line protocol (GEN <max_new> key=value ... <ids> -> T <id> /
DONE ...).  Prompts are built and tokenized by Mistral's own `mistral-common` (tekken.json, v15, with reasoning_effort
low / high / max); the reply's tokens are split into reasoning ([THINK] .. [/THINK]), text and tool calls.

    python nc_server.py --config strata-nemochonk-nano.json [--port 8080]

Config (JSON): exe, model (the pack folder), tokenizer (tekken.json), max_context, engine_args (list), env (dict),
lib_dirs (list), model_name, reasoning_effort ("low" | "high" | "max", the default when a request names none),
temperature (default 1.0), min_p (default 0.005), host, port, log.
One request at a time (the engine holds one conversation).  Endpoints: /health, /v1/models, /v1/chat/completions.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parents[3] / "terminal" / "serve" / "web"
WEB_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
             ".svg": "image/svg+xml", ".json": "application/json; charset=utf-8", ".woff2": "font/woff2"}

from mistral_common.protocol.instruct.messages import AssistantMessage, ImageChunk, SystemMessage, TextChunk, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def log(*a):
    print(time.strftime("%H:%M:%S"), "[nc]", *a, file=sys.stderr, flush=True)


class Engine:
    def __init__(self, cfg: dict):
        env = dict(os.environ)
        env.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
        for d in cfg.get("lib_dirs") or []:
            env["PATH"] = d + os.pathsep + env.get("PATH", "")
        mc = cfg.get("max_context", 0)
        mc_str = "0" if str(mc).lower() == "auto" else str(mc)
        cmd = [cfg["exe"], "--pack", cfg["model"], "--serve", "--ctx", mc_str]
        cmd += [str(x) for x in cfg.get("engine_args") or []]
        self.log = open(cfg["log"], "ab") if cfg.get("log") else None
        log("starting the engine:", " ".join(cmd))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log or subprocess.DEVNULL,
                                  env=env, text=True, encoding="utf-8", bufsize=1)
        self.ctx = 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("the engine ended before READY (see its log)")
            if line.startswith("READY"):
                f = line.split()
                self.ctx = int(f[1])
                # an engine from 19/12 on also says its expert slots in VRAM, the experts, and those slots' MiB
                self.slots, self.experts, self.slot_mib = (int(f[2]), int(f[3]), float(f[4])) if len(f) >= 5 else (None, None, None)
                break
        log("engine ready, context", self.ctx)
        self.write_lock = threading.Lock()
        self.req_lock = threading.Lock()
        self.next_rid = 1
        self.pending: dict[int, dict] = {}
        self._closing = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _send(self, line: str):
        with self.write_lock:
            self.p.stdin.write(line)
            self.p.stdin.flush()

    def _read_loop(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                with self.req_lock:
                    for st in self.pending.values():
                        st["err"] = RuntimeError("the engine ended during a request")
                        st["ev"].set()
                    self.pending.clear()
                if not self._closing:
                    log("engine exited unexpectedly (code", self.p.poll(), "), shutting down server")
                    os._exit(1)
                return
            line = line.rstrip("\n")
            if line.startswith("BT "):
                f = line.split()
                rid, tok = int(f[1]), int(f[2])
                with self.req_lock:
                    st = self.pending.get(rid)
                if st is None:
                    continue
                if st["err"] is None:
                    try:
                        st["on_token"](tok)
                    except Exception as e:
                        st["err"] = e
                if not st["stopped"] and (st["err"] is not None or st["should_stop"]()):
                    st["stopped"] = True
                    try:
                        self._send(f"BSTOP {rid}\n")
                    except Exception:
                        pass
            elif line.startswith("BPP "):
                f = line.split()
                rid, done_tok, tot = int(f[1]), int(f[2]), int(f[3])
                with self.req_lock:
                    st = self.pending.get(rid)
                if st is not None and st["progress"] is not None:
                    try:
                        st["progress"](done_tok, tot)
                    except Exception:
                        pass
            elif line.startswith("BDONE "):
                f = line.split()
                rid = int(f[1])
                d = {"produced": int(f[2]), "prompt": int(f[3]), "prompt_ms": float(f[4]), "gen_ms": float(f[5]),
                     "finish": f[6], "reused": None, "drafts": None, "accepted": None}
                if len(f) >= 10:
                    d.update(reused=int(f[7]), drafts=int(f[8]), accepted=int(f[9]))
                with self.req_lock:
                    st = self.pending.pop(rid, None)
                if st is not None:
                    st["res"] = d
                    st["ev"].set()
            elif line.startswith("BERR "):
                p = line.split(" ", 2)
                rid = int(p[1])
                msg = p[2] if len(p) > 2 else "engine error"
                with self.req_lock:
                    st = self.pending.pop(rid, None)
                if st is not None:
                    st["err"] = ValueError(msg)
                    st["ev"].set()

    def generate(self, ids: list[int], max_new: int, sampling: dict, on_token, should_stop, emb: str | None = None,
                 progress=None) -> dict:
        """Runs one request concurrently via BGEN <rid>; on_token(id) per token. Returns the DONE fields."""
        keys = " ".join(f"{k}={v}" for k, v in sampling.items() if v is not None)
        if emb:
            keys += f" emb={emb}"
        ev = threading.Event()
        st = {"on_token": on_token, "should_stop": should_stop, "progress": progress,
              "stopped": False, "err": None, "res": None, "ev": ev}
        with self.req_lock:
            rid = self.next_rid
            self.next_rid += 1
            self.pending[rid] = st
        cmd = f"BGEN {rid} {max_new} {keys} {','.join(map(str, ids))}\n".replace("  ", " ")
        try:
            self._send(cmd)
        except Exception:
            with self.req_lock:
                self.pending.pop(rid, None)
            raise
        ev.wait()
        if st["err"] is not None:
            if st["res"] is not None:
                log("client gone: the engine stopped after", st["res"]["produced"], "tokens")
            raise st["err"]
        return st["res"]

    def close(self):
        self._closing = True
        try:
            self.p.stdin.close()
            self.p.wait(timeout=20)
        except Exception:
            self.p.kill()


class Reply:
    """The reply's tokens split into reasoning, text and tool calls, decoded incrementally."""

    def __init__(self, tk):
        self.tk = tk
        self.THINK, self.ETHINK = tk.get_special_token("[THINK]"), tk.get_special_token("[/THINK]")
        self.TOOL, self.ARGS, self.CALLID = (tk.get_special_token(s) for s in ("[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"))
        self.mode = "text"
        self.seg: list[int] = []        # ids of the current text / reasoning segment
        self.sent = 0                   # characters of the segment already emitted
        self.text, self.reasoning = "", ""
        self.calls: list[list[int]] = []

    def _flush(self, final=False) -> str:
        if not self.seg:
            return ""
        s = self.tk.decode(self.seg)
        incomplete = False
        if not final:
            while s.endswith("\ufffd"):   # an unfinished UTF-8 sequence: wait for its last bytes
                s = s[:-1]
                incomplete = True
        out = s[self.sent:]
        if not incomplete or final:
            self.seg.clear()
            self.sent = 0
        else:
            self.sent = len(s)
        return out

    def feed(self, t: int) -> tuple[str, str]:
        """One token -> (kind, text delta); kind is 'text', 'reasoning' or '' (nothing to show)."""
        if self.mode == "tool":
            if t == self.TOOL:
                self.calls.append([])
            else:
                self.calls[-1].append(t)
            return "", ""
        if t in (self.THINK, self.ETHINK, self.TOOL):
            kind, d = self.mode, self._flush(final=True)
            self._add(kind, d)
            self.seg, self.sent = [], 0
            if t == self.TOOL:
                self.mode = "tool"
                self.calls.append([])
            else:
                self.mode = "reasoning" if t == self.THINK else "text"
            return (kind, d) if d else ("", "")
        if self.tk.is_special(t):
            return "", ""
        self.seg.append(t)
        d = self._flush()
        self._add(self.mode, d)
        return (self.mode, d) if d else ("", "")

    def _add(self, kind: str, d: str):
        if kind == "reasoning":
            self.reasoning += d
        else:
            self.text += d

    def finish(self) -> tuple[str, str]:
        if self.mode == "tool":
            return "", ""
        kind, d = self.mode, self._flush(final=True)
        self._add(kind, d)
        return (kind, d) if d else ("", "")

    def tool_calls(self) -> list[dict]:
        out = []
        for ids in self.calls:
            name_ids, arg_ids, cur = [], [], "name"
            for t in ids:
                if t == self.ARGS:
                    cur = "args"
                elif t == self.CALLID:
                    cur = "id"
                elif self.tk.is_special(t):
                    continue
                elif cur == "name":
                    name_ids.append(t)
                elif cur == "args":
                    arg_ids.append(t)
            name, args = self.tk.decode(name_ids).strip(), self.tk.decode(arg_ids).strip()
            if not name:
                continue
            out.append({"id": "call_" + uuid.uuid4().hex[:9], "type": "function", "function": {"name": name, "arguments": args or "{}"}})
        return out


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for c in content:
        if isinstance(c, dict) and c.get("type") == "text":
            parts.append(c.get("text", ""))
    return "\n".join(parts)


def load_picture(c: dict):
    """An OpenAI image part (image_url / input_image: a data: URL, an http(s) URL or a local path) as a PIL image, no
    larger than NC_VISION_MAX pixels on its longer side (the encoder's attention grows with the square of the patches)."""
    import base64, io
    from PIL import Image
    u = c.get("image_url")
    url = u.get("url") if isinstance(u, dict) else (u or c.get("url") or "")
    if url.startswith("data:"):
        img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    elif url.startswith(("http://", "https://")):
        import urllib.request
        img = Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()))
    else:
        img = Image.open(url)
    img = img.convert("RGB")
    cap = int(os.environ.get("NC_VISION_MAX", "1024"))
    if cap > 0 and max(img.size) > cap:
        r = cap / max(img.size)
        img = img.resize((max(28, round(img.size[0] * r)), max(28, round(img.size[1] * r))), Image.BICUBIC)
    return img


def user_content(content):
    """A user message's content for mistral_common: plain text, or text and picture chunks in order."""
    if content is None or isinstance(content, str):
        return content or ""
    if not any(isinstance(c, dict) and c.get("type") in ("image_url", "input_image") for c in content):
        return text_of(content)
    chunks = []
    for c in content:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "text" and c.get("text"):
            chunks.append(TextChunk(text=c["text"]))
        elif c.get("type") in ("image_url", "input_image"):
            chunks.append(ImageChunk(image=load_picture(c)))
    return chunks


def build_request(req: dict, default_effort: str) -> ChatCompletionRequest:
    msgs = []
    for m in req.get("messages") or []:
        role = m.get("role")
        if role in ("system", "developer"):
            msgs.append(SystemMessage(content=text_of(m.get("content"))))
        elif role == "user":
            msgs.append(UserMessage(content=user_content(m.get("content"))))
        elif role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                f = c.get("function") or {}
                args = f.get("arguments", "{}")
                calls.append(ToolCall(id=str(c.get("id") or "")[-9:].rjust(9, "0"), function=FunctionCall(name=f.get("name", ""), arguments=args if isinstance(args, str) else json.dumps(args))))
            txt = text_of(m.get("content"))
            if not txt and not calls:
                # an empty reply (cut, or all thinking): the tokenizer refuses an empty turn; a space keeps the turns as
                # they were, so the conversation still starts with the last prompt (the engine reuses it)
                txt = " "
            msgs.append(AssistantMessage(content=txt if txt else None, tool_calls=calls or None))
        elif role == "tool":
            msgs.append(ToolMessage(content=text_of(m.get("content")), tool_call_id=str(m.get("tool_call_id") or "")[-9:].rjust(9, "0")))
        else:
            raise ValueError(f"unknown role {role!r}")
    tools = []
    for t in req.get("tools") or []:
        f = t.get("function") or {}
        tools.append(Tool(function=Function(name=f.get("name", ""), description=f.get("description", "") or "", parameters=f.get("parameters") or {"type": "object", "properties": {}})))
    eff = str(req.get("reasoning_effort") or default_effort).lower()
    eff = {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}.get(eff, "high")
    return ChatCompletionRequest(messages=msgs, tools=tools or None, reasoning_effort=eff)


class Service:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tok = MistralTokenizer.from_file(cfg["tokenizer"])
        self.tk = self.tok.instruct_tokenizer.tokenizer
        self.engine = Engine(cfg)
        self.model = cfg.get("model_name", "nemochonk-nano")
        self.effort = cfg.get("reasoning_effort", "high")
        self.live = {"state": "idle", "tok_s": None, "queued": 0}
        self.live_lock = threading.Lock()
        self.active_reqs = 0
        self.recent_toks = collections.deque()
        # the Monitor tab's data (GET /metrics), as Strata's server gives it: the finished requests (newest last),
        # the totals since the start, and the hardware sampler (terminal/serve/telemetry.py) with a minute of history
        self.history = collections.deque(maxlen=500)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0, "drafts_offered": 0, "drafts_accepted": 0}
        self.telemetry = None
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "terminal"))
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self.live.get("tok_s") if self.live["state"] == "generating" else None,
                                                      "tok_s_mean": self.live.get("tok_s_mean") if self.live["state"] == "generating" else None,
                                                      "prefill_tok_s_mean": self.live.get("prefill_tok_s_mean") if self.live["state"] == "reading" else None})
        except Exception as e:
            log("no hardware readings for the Monitor:", e)
        # pictures: the image encoder (nc_vision.py) from the official checkpoint next to the tokenizer, loaded at the
        # first picture (3.3 GB of RAM); its outputs are kept per picture for the next turns of a conversation
        self.vision_dir = cfg.get("vision_dir", os.path.dirname(cfg["tokenizer"]))
        self.vision_ok = bool(cfg.get("vision", True)) and os.path.exists(os.path.join(self.vision_dir, "consolidated.safetensors.index.json"))
        self.vision = None
        self.vision_lock = threading.Lock()
        self.vision_cache: dict[str, "object"] = {}

    def metrics(self, all_requests: bool) -> dict:
        """GET /metrics: what the Monitor tab shows, in the form Strata's own server gives it (terminal/serve/server.py)."""
        now = time.time()
        with self.live_lock:
            live = dict(self.live)
            hist = list(self.history)
            t = dict(self.totals)
        started, first = live.pop("started", None), live.pop("first_token", None)
        busy = live["state"] in ("reading", "generating")
        live.update(phase=live.get("phase") if busy else None, elapsed_s=round(now - started, 1) if busy and started else None,
                    reused=None, tok_s_window_s=3.0 if live["state"] == "generating" else None)
        e = self.engine
        engine = {"model": self.model, "max_context": e.ctx, "images": self.vision_ok, "gen": 1, "family": "nemochonk",
                  "expert_slots": e.slots, "expert_cache_mib": e.slot_mib, "experts": e.experts}
        tel = self.telemetry.snapshot() if self.telemetry else {"now": {}, "history": {}, "static": {}}
        last = hist[-1] if hist else None
        cache = {"enabled": True, "requests": t["requests"], "prompt_tokens": t["prompt_tokens"], "reused_tokens": t["reused"],
                 "requests_reused": sum(1 for r in hist if r.get("reused")),
                 "last_prompt": last["prompt_tokens"] if last else None, "last_reused": last.get("reused") if last else None}
        return {"engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
                "conversation_cache": cache, "requests_kept": len(hist), "totals": dict(t),
                "hardware": tel["now"], "hardware_static": tel["static"], "history": tel["history"], "time": now}

    def picture_rows(self, images) -> str | None:
        """The [IMG] rows of all the request's pictures, in order, written to a file for the engine (None: no picture)."""
        if not images:
            return None
        if not self.vision_ok:
            raise ValueError("this server has no image encoder (the official checkpoint is not next to the tokenizer)")
        import hashlib, tempfile
        import numpy as np
        rows = []
        with self.vision_lock:
            for img in images:
                key = hashlib.sha1(img.tobytes()).hexdigest() + str(img.shape)
                r = self.vision_cache.get(key)
                if r is None:
                    if self.vision is None:
                        t = time.time()
                        from nc_vision import Vision
                        self.vision = Vision(self.vision_dir, int(self.cfg.get("vision_threads", 6)))
                        log(f"image encoder loaded in {time.time() - t:.1f} s")
                    t = time.time()
                    r = self.vision.encode(img)
                    log(f"picture {img.shape[2]}x{img.shape[1]}: {r.shape[0]} tokens in {time.time() - t:.1f} s")
                    self.vision_cache[key] = r
                    while len(self.vision_cache) > 16:
                        self.vision_cache.pop(next(iter(self.vision_cache)))
                rows.append(r)
        f = tempfile.NamedTemporaryFile(prefix="nc-img-", suffix=".f32", delete=False)
        np.concatenate(rows, 0).astype(np.float32).tofile(f)
        f.close()
        return f.name

    def run(self, req: dict, emit, abort_check=None):
        """emit(kind, delta) for 'text' / 'reasoning'; returns (reply, done fields)."""
        enc = self.tok.encode_chat_completion(build_request(req, self.effort))
        if enc.images:
            self.live.update(state="reading", phase="reading the pictures")
        try:
            emb = self.picture_rows(enc.images)
        finally:
            self.live["phase"] = None
        ids = list(enc.tokens)
        max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 8192)
        max_new = max(1, min(max_new, self.engine.ctx - len(ids) - 1))
        if len(ids) + 1 >= self.engine.ctx:
            raise ValueError(f"the prompt ({len(ids)} tokens) does not fit the context ({self.engine.ctx})")
        temp = req.get("temperature")
        # Mistral's advice for this model: temperature 1.0, top_p 1.0, min_p 0.005
        minp = req.get("min_p")
        top_p = float(req["top_p"]) if req.get("top_p") is not None else None
        top_k = int(req["top_k"]) if req.get("top_k") is not None else None
        seed = int(req["seed"]) if req.get("seed") is not None else None
        samp = {"temperature": float(self.cfg.get("temperature", 1.0)) if temp is None else float(temp), "top_p": top_p,
                "top_k": top_k, "min_p": float(self.cfg.get("min_p", 0.005)) if minp is None else float(minp), "seed": seed}
        rep = Reply(self.tk)
        stops = req.get("stop") or []
        stops = [stops] if isinstance(stops, str) else list(stops)
        max_stop = max((len(s) for s in stops if s), default=0)
        state = {"stop": False}

        live = self.live
        gen = {"n": 0, "t": None}
        read = {"t": None, "first": None}
        t0 = time.time()

        def progress(done_tokens, total):
            now = time.time()
            if read["t"] is None:
                read["t"], read["first"] = now, done_tokens
            with self.live_lock:
                live["prompt_read"] = done_tokens
                if now > read["t"] + 0.5:
                    live["prefill_tok_s_mean"] = round((done_tokens - read["first"]) / (now - read["t"]), 1)

        def on_token(t):
            now = time.time()
            with self.live_lock:
                if gen["t"] is None:
                    gen["t"] = now
                    live.update(state="generating", prompt_read=None, first_token=now)
                gen["n"] += 1
                live["generated"] = gen["n"]
                rec = self.recent_toks               # aggregate rate over the last 3 s across all parallel agents
                rec.append(now)
                while rec and rec[0] < now - 3.0:
                    rec.popleft()
                if len(rec) > 1:
                    live["tok_s"] = round((len(rec) - 1) / max(rec[-1] - rec[0], 1e-3), 1)
                if gen["n"] > 1:
                    live["tok_s_mean"] = round((gen["n"] - 1) / max(now - gen["t"], 1e-3), 1)
            kind, d = rep.feed(t)
            if d:
                emit(kind, d)
            if stops and max_stop > 0:
                tail = rep.text[-(max_stop + len(d) + 4):]
                if any(s and s in tail for s in stops):
                    state["stop"] = True
            if abort_check and (gen["n"] & 15) == 0 and abort_check():
                state["stop"] = True

        max_b = int(self.cfg.get("env", {}).get("NC_MAX_BATCH", 8))
        with self.live_lock:
            self.active_reqs += 1
            live["queued"] = max(0, self.active_reqs - max_b)
            if self.active_reqs == 1:
                live.update(state="reading", prompt_tokens=len(ids), prompt_total=len(ids), prompt_read=0, max_tokens=max_new,
                            generated=0, started=t0, tok_s=None, tok_s_mean=None, prefill_tok_s_mean=None)
        try:
            done = self.engine.generate(ids, max_new, samp, on_token, lambda: state["stop"], emb, progress)
        finally:
            with self.live_lock:
                self.active_reqs -= 1
                live["queued"] = max(0, self.active_reqs - max_b)
                if self.active_reqs <= 0:
                    self.active_reqs = 0
                    live["state"] = "idle"
                    self.recent_toks.clear()
                    for k in ("prompt_tokens", "prompt_read", "prompt_total", "max_tokens", "generated", "started", "first_token",
                              "tok_s", "tok_s_mean", "prefill_tok_s_mean"):
                        live.pop(k, None)
            if emb:
                try:
                    os.remove(emb)
                except OSError:
                    pass
        kind, d = rep.finish()
        if d:
            emit(kind, d)
        done["wall_s"] = time.time() - t0
        n, reused = done["produced"], done["reused"]
        with self.live_lock:
            self.history.append({
                "id": "nc-" + uuid.uuid4().hex[:12], "time": t0, "duration_s": round(done["wall_s"], 1), "finish": done["finish"],
                "gen": 1, "prompt_tokens": done["prompt"], "reused": reused, "output_tokens": n,
                "prompt_total": done["prompt"], "prompt_read": done["prompt"] - (reused or 0),
                "prompt_ms": done["prompt_ms"], "decode_ms": done["gen_ms"],
                "decode_tok_s": round(1000 * n / done["gen_ms"], 1) if n >= 2 and done["gen_ms"] > 0 else None,
                "hit_rate": None, "pcie_share": None, "pictures": len(enc.images) or None,
                "drafts_offered": done["drafts"], "drafts_accepted": done["accepted"]})
            t = self.totals
            t["requests"] += 1
            t["prompt_tokens"] += done["prompt"]
            t["reused"] += reused or 0
            t["output_tokens"] += n
            t["prompt_ms"] += done["prompt_ms"]
            t["decode_ms"] += done["gen_ms"]
            t["drafts_offered"] += done["drafts"] or 0
            t["drafts_accepted"] += done["accepted"] or 0
        log(f"done: prompt {done['prompt']} tok in {done['prompt_ms']:.0f} ms, {done['produced']} generated in {done['gen_ms']:.0f} ms"
            f" ({1000 * done['produced'] / max(done['gen_ms'], 1e-3):.1f} tok/s), finish {done['finish']}")
        return rep, done


def make_handler(svc: Service):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _file(self, f: Path, ctype: str):
            b = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _web(self, path: str) -> bool:
            """Strata's web page (terminal/serve/web of this checkout): /, /web/<file>, its fonts, locales and KaTeX."""
            if path in ("", "/"):
                f = WEB / "index.html"
                if f.is_file():
                    self._file(f, "text/html; charset=utf-8")
                    return True
                return False
            if path.startswith("/fonts/"):
                path = "/web" + path
            if not path.startswith("/web/") or any(c in path for c in ("\\", ":", "%", "\0")) or ".." in path:
                return False
            f = (WEB / path[len("/web/"):]).resolve()
            ctype = WEB_TYPES.get(f.suffix)
            if ctype and f.is_relative_to(WEB.resolve()) and f.is_file():
                self._file(f, ctype)
                return True
            return False

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if self._web(path):
                return
            if path in ("/health", "/api/health"):
                self._json(200, {"status": "ok", "max_context": svc.engine.ctx, "model": svc.model, "family": "nemochonk",
                                 "images": svc.vision_ok, "api_key": False, "image_generation": False, "loaded": True,
                                 "service": "strata"})
            elif path == "/metrics":
                self._json(200, svc.metrics("requests=all" in self.path))
            elif self.path.startswith("/v1/models"):
                self._json(200, {"object": "list", "data": [{"id": svc.model, "object": "model", "owned_by": "local",
                                                              "context_length": svc.engine.ctx, "max_model_len": svc.engine.ctx}]})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"):
                self._json(404, {"error": {"message": "not found"}})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except Exception as e:
                self._json(400, {"error": {"message": f"bad JSON: {e}"}})
                return
            rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            stream = bool(req.get("stream"))

            def finish_of(rep, done, calls=None):
                has_calls = bool(calls) if calls is not None else bool(rep.tool_calls())
                return "tool_calls" if has_calls else ("length" if done["finish"] == "length" else "stop")

            def usage_of(done):
                return {"prompt_tokens": done["prompt"], "completion_tokens": done["produced"], "total_tokens": done["prompt"] + done["produced"]}

            if not stream:
                import select, socket
                def client_gone():
                    try:
                        r, _, _ = select.select([self.connection], [], [], 0)
                        if r and len(self.connection.recv(1, socket.MSG_PEEK)) == 0:
                            return True
                    except Exception:
                        return True
                    return False
                try:
                    rep, done = svc.run(req, lambda k, d: None, abort_check=client_gone)
                except ValueError as e:
                    self._json(400, {"error": {"message": str(e)}})
                    return
                except Exception as e:
                    self._json(500, {"error": {"message": str(e)}})
                    return
                msg = {"role": "assistant", "content": rep.text or None}
                if rep.reasoning:
                    msg["reasoning_content"] = rep.reasoning
                calls = rep.tool_calls()
                if calls:
                    msg["tool_calls"] = calls
                self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": svc.model,
                                 "choices": [{"index": 0, "message": msg, "finish_reason": finish_of(rep, done)}],
                                 "usage": usage_of(done),
                                 "timings": {"prompt_ms": done["prompt_ms"], "predicted_ms": done["gen_ms"],
                                             "predicted_per_second": 1000 * done["produced"] / max(done["gen_ms"], 1e-3)}})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def chunk(obj):
                b = ("data: " + (obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)) + "\n\n").encode("utf-8")
                self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
                self.wfile.flush()

            def piece(delta, fin=None, extra=None):
                o = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": svc.model,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
                if extra:
                    o.update(extra)
                chunk(o)

            try:
                piece({"role": "assistant", "content": ""})
                rep, done = svc.run(req, lambda k, d: piece({"reasoning_content": d} if k == "reasoning" else {"content": d}))
                calls = rep.tool_calls()
                if calls:
                    piece({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]})
                piece({}, finish_of(rep, done), {"usage": usage_of(done)})
                chunk("[DONE]")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except Exception as e:
                try:
                    chunk({"error": {"message": str(e)}})
                except Exception:
                    return
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except Exception:
                pass

    return H


def main():
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--host", default=None)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    svc = Service(cfg)
    host, port = a.host or cfg.get("host", "127.0.0.1"), a.port or int(cfg.get("port", 8080))
    srv = ThreadingHTTPServer((host, port), make_handler(svc))
    log(f"listening on http://{host}:{port}  (model {svc.model})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        svc.engine.close()


if __name__ == "__main__":
    main()
