#!/usr/bin/env python3
"""Local Interactive Web Chat UI for ExpertFlow + SpecMoE on Apple Silicon (100+ tok/s on Qwen3.6-35B-A3B).

Launch:
    PYTHONPATH=src python3 scripts/chat_ui.py --port 8765
Open:
    http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.exp2_m5_qwen36_spec import CODING_EDIT_USER, MODEL_DIR, load_qwen36_fused  # noqa: E402
from specmoe.config import SpecMoEConfig  # noqa: E402
from specmoe.mlx_gdn_rollback import SpeculativeHybridCacheManager  # noqa: E402
from specmoe.mlx_spec_engine import (  # noqa: E402
    PromptLookupDrafter,
    SpecMoEVerifyTracker,
    patch_qwen3_moe_for_specmoe,
)

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpecMoE + ExpertFlow — Live Apple M5 Chat (100+ tok/s)</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --dim:#8b949e; --green:#3fb950; --blue:#58a6ff; --amber:#d29922; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; }
  header { padding:14px 24px; background:var(--card); border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; }
  .brand { font-weight:700; font-size:17px; display:flex; align-items:center; gap:10px; }
  .pill { font-size:12px; padding:3px 9px; border-radius:999px; background:#1f3b26; color:var(--green); border:1px solid #2ea043; font-weight:600; }
  .controls { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  select, button { background:#21262d; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 12px; font-size:13px; cursor:pointer; }
  button.primary { background:#238636; border-color:#2ea043; font-weight:600; }
  button:hover { filter:brightness(1.12); }
  .hud { padding:10px 24px; background:#11161d; border-bottom:1px solid var(--border); display:flex; gap:24px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13px; flex-wrap:wrap; }
  .hud span b { color:var(--green); font-size:15px; }
  #chat { flex:1; overflow-y:auto; padding:20px 24px; display:flex; flex-direction:column; gap:16px; max-width:980px; width:100%; margin:0 auto; }
  .msg { padding:14px 18px; border-radius:12px; line-height:1.55; white-space:pre-wrap; word-wrap:break-word; }
  .msg.user { background:#1f2937; align-self:flex-end; max-width:85%; border:1px solid #374151; }
  .msg.bot { background:var(--card); align-self:stretch; border:1px solid var(--border); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13.5px; }
  footer { padding:14px 24px; background:var(--card); border-top:1px solid var(--border); }
  .input-row { max-width:980px; margin:0 auto; display:flex; gap:10px; }
  textarea { flex:1; background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:10px; padding:10px 14px; font-size:14px; resize:none; height:52px; font-family:inherit; }
</style>
</head>
<body>
<header>
  <div class="brand">SpecMoE + ExpertFlow <span class="pill">Qwen3.6-35B-A3B · Apple M5 24GB</span></div>
  <div class="controls">
    <select id="mode">
      <option value="budget16" selected>SpecMoE Budget=16 (100+ tok/s, best quality/speed)</option>
      <option value="lossless">SpecMoE Lossless (89 tok/s, Exact GDN Rollback)</option>
      <option value="budget12">SpecMoE Budget=12 (109 tok/s, aggressive)</option>
      <option value="baseline">Baseline 1-token (51 tok/s, ExpertFlow Fused w13)</option>
    </select>
    <button onclick="loadDemo()">Load 100+ tok/s Refactoring Demo</button>
  </div>
</header>
<div class="hud">
  <span>Speed: <b id="tps">0.0 tok/s</b></span>
  <span>Tokens: <b id="toks">0</b></span>
  <span>Elapsed: <b id="el">0.00s</b></span>
  <span>Avg Accepted: <b id="acc">—</b></span>
  <span>Peak RAM: <b id="ram">—</b></span>
</div>
<div id="chat"></div>
<footer>
  <div class="input-row">
    <textarea id="prompt" placeholder="Ask Qwen3.6-35B-A3B anything (or click 'Load 100+ tok/s Refactoring Demo')..."></textarea>
    <button class="primary" id="sendBtn" onclick="send()">Send</button>
  </div>
</footer>
<script>
const DEMO_PROMPT = __DEMO_PROMPT__;
const chat = document.getElementById('chat');
const promptEl = document.getElementById('prompt');
function loadDemo() { promptEl.value = DEMO_PROMPT; promptEl.focus(); }
promptEl.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });

async function send() {
  const text = promptEl.value.trim();
  if (!text) return;
  promptEl.value = '';
  const u = document.createElement('div'); u.className = 'msg user'; u.textContent = text; chat.appendChild(u);
  const b = document.createElement('div'); b.className = 'msg bot'; b.textContent = 'Prefilling prompt...'; chat.appendChild(b);
  chat.scrollTop = chat.scrollHeight;
  let firstDelta = true;

  const mode = document.getElementById('mode').value;
  document.getElementById('sendBtn').disabled = true;
  try {
    const resp = await fetch('/api/stream', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt: text, mode: mode, max_tokens: 300})
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        const p = line.trim();
        if (!p.startsWith('data: ')) continue;
        const ev = JSON.parse(p.slice(6));
        if (ev.delta) {
          if (firstDelta) { b.textContent = ''; firstDelta = false; }
          b.textContent += ev.delta;
          chat.scrollTop = chat.scrollHeight;
        }
        if (ev.tps !== undefined) document.getElementById('tps').textContent = ev.tps.toFixed(1) + ' tok/s';
        if (ev.tokens !== undefined) document.getElementById('toks').textContent = ev.tokens;
        if (ev.elapsed !== undefined) document.getElementById('el').textContent = ev.elapsed.toFixed(2) + 's';
        if (ev.acc !== undefined) document.getElementById('acc').textContent = ev.acc;
        if (ev.ram !== undefined) document.getElementById('ram').textContent = ev.ram.toFixed(2) + ' GiB';
      }
    }
  } catch (err) {
    b.textContent += '\n[Error: ' + err + ']';
  }
  document.getElementById('sendBtn').disabled = false;
}
</script>
</body>
</html>
""".replace("__DEMO_PROMPT__", json.dumps(CODING_EDIT_USER))


class _EngineState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        # Pin Metal working set in RAM so macOS never swaps model weights to SSD
        try:
            max_ws = int(mx.device_info().get("max_recommended_working_set_size", 18 * 1024**3))
            mx.set_wired_limit(max_ws)
        except Exception:
            pass
        print("Loading Qwen3.6-35B-A3B (ExpertFlow Fused w13 3-bit, gs=128)...", flush=True)
        self.model, self.tok = load_qwen36_fused(MODEL_DIR, moe_bits=3, moe_gs=128)
        self.tracker = SpecMoEVerifyTracker(SpecMoEConfig(mode="budgeted", expert_budget=16))
        patch_qwen3_moe_for_specmoe(self.model, self.tracker)
        self.drafter = PromptLookupDrafter()
        # Warmup Metal pipelines once so the very first user message flies immediately
        for _ in self.stream_tokens("Hi", "budget16", 4):
            pass
        print(f"READY in {time.perf_counter() - t0:.1f}s!", flush=True)

    def stream_tokens(self, user_text: str, mode: str, max_tokens: int):
        with self.lock:
            if mode == "baseline":
                self.tracker.config = SpecMoEConfig(mode="lossless")
                draft_k = 0
            elif mode == "lossless":
                self.tracker.config = SpecMoEConfig(mode="lossless")
                draft_k = 6
            elif mode == "budget16":
                self.tracker.config = SpecMoEConfig(mode="budgeted", expert_budget=16)
                draft_k = 6
            else:
                self.tracker.config = SpecMoEConfig(mode="budgeted", expert_budget=12)
                draft_k = 6

            msgs = [{"role": "user", "content": user_text}]
            try:
                prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompt_ids = self.tok.encode(prompt)

            cache = make_prompt_cache(self.model)
            cache_mgr = SpeculativeHybridCacheManager(cache)
            self.tracker.active_verify = False
            logits = None
            for pos in range(0, len(prompt_ids), 64):
                logits = self.model(mx.array([prompt_ids[pos : pos + 64]]), cache=cache)
                mx.eval(logits, *[c.state for c in cache if hasattr(c, "state")])
            assert logits is not None

            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            generated = [next_tok]
            history = list(prompt_ids) + [next_tok]
            eos_ids = set(getattr(self.tok, "eos_token_ids", None) or [getattr(self.tok, "eos_token_id", -1)])

            t0 = time.perf_counter()
            v_steps, tot_acc = 0, 0
            prev_text = self.tok.decode(generated)
            yield {"delta": prev_text, "tokens": 1, "elapsed": 0.01, "tps": 0.0, "acc": "—", "ram": mx.get_peak_memory() / (1024.0**3)}

            while len(generated) < max_tokens and next_tok not in eos_ids:
                rem = max_tokens - len(generated)
                draft_toks = self.drafter.propose(history, min(draft_k, rem - 1)) if draft_k > 0 and rem > 1 else []
                if not draft_toks:
                    self.tracker.active_verify = False
                    logits = self.model(mx.array([[next_tok]]), cache=cache)
                    next_tok = int(mx.argmax(logits[0, -1, :]).item())
                    generated.append(next_tok)
                    history.append(next_tok)
                    el = time.perf_counter() - t0
                    full_text = self.tok.decode(generated)
                    delta = full_text[len(prev_text) :]
                    prev_text = full_text
                    yield {
                        "delta": delta,
                        "tokens": len(generated),
                        "elapsed": el,
                        "tps": len(generated) / max(1e-6, el),
                        "acc": f"{tot_acc / v_steps:.2f}" if v_steps else "1.00",
                        "ram": mx.get_peak_memory() / (1024.0**3),
                    }
                    continue

                k_len = len(draft_toks)
                verify_in = [next_tok] + draft_toks
                cache_mgr.snapshot()
                self.tracker.active_verify = True
                logits = self.model(mx.array([verify_in]), cache=cache)
                self.tracker.active_verify = False
                preds = mx.argmax(logits[0], axis=-1).tolist()

                n_match = 0
                for i in range(k_len):
                    if preds[i] == draft_toks[i]:
                        n_match += 1
                    else:
                        break
                bonus_tok = int(preds[n_match])
                acc = draft_toks[:n_match] + [bonus_tok]
                v_steps += 1
                tot_acc += len(acc)

                committed = cache_mgr.commit_or_rollback(n_accepted=n_match + 1, total_verified=k_len + 1)
                if not committed:
                    _ = self.model(mx.array([verify_in[: n_match + 1]]), cache=cache)

                for tid in acc:
                    generated.append(tid)
                    history.append(tid)
                    next_tok = tid
                    if len(generated) >= max_tokens or tid in eos_ids:
                        break
                el = time.perf_counter() - t0
                full_text = self.tok.decode(generated)
                delta = full_text[len(prev_text) :]
                prev_text = full_text
                yield {
                    "delta": delta,
                    "tokens": len(generated),
                    "elapsed": el,
                    "tps": len(generated) / max(1e-6, el),
                    "acc": f"{tot_acc / v_steps:.2f}",
                    "ram": mx.get_peak_memory() / (1024.0**3),
                }
            mx.clear_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    state = _EngineState()

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a) -> None:
            pass

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/stream":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for ev in state.stream_tokens(
                    str(payload.get("prompt", "")),
                    str(payload.get("mode", "budget16")),
                    int(payload.get("max_tokens", 300)),
                ):
                    if ev.get("delta"):
                        ev["delta"] = ev["delta"].replace("<|im_end|>", "")
                    chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except BrokenPipeError:
                pass

    srv = HTTPServer((args.host, args.port), _Handler)
    print(f"SpecMoE Live Chat UI running at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
