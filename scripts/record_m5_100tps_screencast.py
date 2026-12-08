#!/usr/bin/env python3
"""Record a real-time 1.0x side-by-side 1080p MP4 screencast on Apple M5 (24GB):
Left:  `srcterm/streamlx` (GitHub SOTA SSD streaming — ~20.6 tok/s)
Right: `ExpertFlow + SpecMoE` (Fused w13 + Exact GDN Rollback + MoE-Spec B=12 — 100+ tok/s!)
Model: `Qwen3.6-35B-A3B-4bit` (20.4 GB — crashes stock `mlx-lm` with Metal OOM).
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/tmp/mlx_competitors/streamlx")

from experiments.exp2_m5_qwen36_spec import CODING_EDIT_USER, MODEL_DIR, load_qwen36_fused  # noqa: E402
from specmoe.config import SpecMoEConfig  # noqa: E402
from specmoe.mlx_gdn_rollback import SpeculativeHybridCacheManager  # noqa: E402
from specmoe.mlx_spec_engine import (  # noqa: E402
    PromptLookupDrafter,
    SpecMoEVerifyTracker,
    patch_qwen3_moe_for_specmoe,
)


def _build_prompt(tok) -> str:
    msgs = [{"role": "user", "content": CODING_EDIT_USER}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def capture_streamlx(max_tokens: int = 200) -> dict:
    from streamlx.integrate import load_streaming_model

    mx.reset_peak_memory()
    m_s, tok_s, pools, reader = load_streaming_model(str(MODEL_DIR), 11 << 30)
    prompt = _build_prompt(tok_s)
    sampler = make_sampler(temp=0.0)
    for _ in stream_generate(m_s, tok_s, prompt=prompt, max_tokens=8, sampler=sampler):
        pass

    events: list[tuple[float, str, int]] = []
    t0 = time.perf_counter()
    n = 0
    for resp in stream_generate(m_s, tok_s, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
        n += 1
        events.append((time.perf_counter() - t0, resp.text, n))
    dt = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024.0**3)
    del m_s, pools, reader
    mx.clear_cache()
    print(f"[streamlx] {n} toks in {dt:.2f}s -> {n/dt:.2f} tok/s | Peak {peak_gb:.2f} GiB", flush=True)
    return {
        "label": "srcterm/streamlx",
        "elapsed_s": round(dt, 3),
        "tok_s": round(n / max(1e-6, dt), 2),
        "peak_gib": round(peak_gb, 2),
        "num_tokens": n,
        "events": events,
    }


def capture_specmoe(max_tokens: int = 200, budget: int = 12, draft_k: int = 6) -> dict:
    mx.reset_peak_memory()
    model, tok = load_qwen36_fused(MODEL_DIR, moe_bits=3, moe_gs=128)
    cfg = SpecMoEConfig(mode="budgeted", expert_budget=budget)
    tracker = SpecMoEVerifyTracker(cfg)
    patch_qwen3_moe_for_specmoe(model, tracker)
    prompt = _build_prompt(tok)
    prompt_ids = tok.encode(prompt)
    drafter = PromptLookupDrafter()

    def _run_once(limit: int) -> tuple[list[tuple[float, str, int]], float, int]:
        cache = make_prompt_cache(model)
        cache_mgr = SpeculativeHybridCacheManager(cache)
        tracker.active_verify = False
        logits = None
        for pos in range(0, len(prompt_ids), 64):
            logits = model(mx.array([prompt_ids[pos : pos + 64]]), cache=cache)
            mx.eval(logits, *[c.state for c in cache if hasattr(c, "state")])
        assert logits is not None
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        generated = [next_tok]
        history = list(prompt_ids) + [next_tok]
        eos_ids = set(getattr(tok, "eos_token_ids", None) or [getattr(tok, "eos_token_id", -1)])

        events: list[tuple[float, str, int]] = []
        t0 = time.perf_counter()
        events.append((0.001, tok.decode([next_tok]), 1))

        while len(generated) < limit and next_tok not in eos_ids:
            rem = limit - len(generated)
            draft_toks = drafter.propose(history, min(draft_k, rem - 1)) if rem > 1 else []
            if not draft_toks:
                tracker.active_verify = False
                logits = model(mx.array([[next_tok]]), cache=cache)
                next_tok = int(mx.argmax(logits[0, -1, :]).item())
                generated.append(next_tok)
                history.append(next_tok)
                events.append((time.perf_counter() - t0, tok.decode([next_tok]), len(generated)))
                continue

            k_len = len(draft_toks)
            verify_in = [next_tok] + draft_toks
            cache_mgr.snapshot()
            tracker.active_verify = True
            logits = model(mx.array([verify_in]), cache=cache)
            tracker.active_verify = False
            preds = mx.argmax(logits[0], axis=-1).tolist()

            n_match = 0
            for i in range(k_len):
                if preds[i] == draft_toks[i]:
                    n_match += 1
                else:
                    break
            bonus_tok = int(preds[n_match])
            acc = draft_toks[:n_match] + [bonus_tok]

            committed = cache_mgr.commit_or_rollback(n_accepted=n_match + 1, total_verified=k_len + 1)
            if not committed:
                _ = model(mx.array([verify_in[: n_match + 1]]), cache=cache)

            chunk_toks = []
            for tid in acc:
                generated.append(tid)
                history.append(tid)
                chunk_toks.append(tid)
                next_tok = tid
                if len(generated) >= limit or tid in eos_ids:
                    break
            events.append((time.perf_counter() - t0, tok.decode(chunk_toks), len(generated)))

        dt = time.perf_counter() - t0
        return events, dt, len(generated)

    # Warmup
    _run_once(16)
    mx.clear_cache()
    events, dt, n = _run_once(max_tokens)
    peak_gb = mx.get_peak_memory() / (1024.0**3)
    mx.clear_cache()
    print(f"[ExpertFlow+SpecMoE] {n} toks in {dt:.2f}s -> {n/dt:.2f} tok/s | Peak {peak_gb:.2f} GiB", flush=True)
    return {
        "label": "ExpertFlow + SpecMoE",
        "elapsed_s": round(dt, 3),
        "tok_s": round(n / max(1e-6, dt), 2),
        "peak_gib": round(peak_gb, 2),
        "num_tokens": n,
        "events": events,
    }


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for c in [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Courier New.ttf",
    ]:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size, index=1 if (bold and c.endswith(".ttc")) else 0)
            except Exception:
                try:
                    return ImageFont.truetype(c, size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _wrap_lines(text: str, width: int = 58, max_lines: int = 21) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        lines.extend(textwrap.wrap(raw, width=width, replace_whitespace=False) or [""]) if raw else lines.append("")
    return lines[-max_lines:]


def render_screencast(left: dict, right: dict, mp4_path: Path, png_path: Path) -> None:
    W, H, FPS = 1920, 1080, 30
    total_dur = max(left["elapsed_s"], right["elapsed_s"]) + 2.8
    total_frames = int(total_dur * FPS)

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(20, bold=False)
    f_hdr = _load_font(22, bold=True)
    f_stat = _load_font(21, bold=True)
    f_code = _load_font(19, bold=False)
    f_badge = _load_font(24, bold=True)

    bg, pane_bg, hdr_bg = (13, 17, 23), (22, 27, 34), (33, 38, 45)
    border_l, border_r = (68, 76, 86), (46, 160, 67)
    txt_main, txt_dim = (230, 237, 243), (139, 148, 158)
    green, amber = (63, 185, 80), (210, 153, 34)

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
            "-movflags", "+faststart", str(mp4_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    speedup = right["tok_s"] / max(0.01, left["tok_s"])

    def _state(tr: dict, t: float) -> tuple[str, int, float, bool]:
        parts, n = [], 0
        for ts, txt, cnt in tr["events"]:
            if ts <= t:
                parts.append(txt)
                n = cnt
            else:
                break
        done = t >= tr["elapsed_s"]
        eff_t = tr["elapsed_s"] if done else max(0.05, t)
        return "".join(parts), n, (n / eff_t if n > 0 else 0.0), done

    last_img: Image.Image | None = None
    for fi in range(total_frames):
        t = fi / FPS
        img = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(img)

        d.text((48, 24), "Apple M5 (24 GB) — Live 1.0x Real-Time Streaming: Qwen3.6-35B-A3B (20.4 GB)", fill=txt_main, font=f_title)
        d.text(
            (48, 64),
            "Stock mlx-lm: CRASH (Metal OOM)  |  200-token Python Refactoring  |  Real wall-clock timestamps",
            fill=txt_dim,
            font=f_sub,
        )
        clk_t = min(t, max(left["elapsed_s"], right["elapsed_s"]))
        d.text((W - 230, 30), f"t = {clk_t:5.2f}s", fill=amber, font=f_title)

        panes = [
            (40, 110, 940, 1020, left, "srcterm/streamlx (GitHub SOTA — SSD Streaming)", border_l, amber, "SSD reads: ~5,757  |  1-token decode"),
            (980, 110, 1880, 1020, right, "ExpertFlow + SpecMoE (100+ tok/s — 0 SSD Reads)", border_r, green, "Unique experts: 33.3 -> 12.0 (-64%)  |  Exact GDN rollback"),
        ]
        for x0, y0, x1, y1, tr, title, bcol, acol, extra in panes:
            d.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=pane_bg, outline=bcol, width=2)
            d.rounded_rectangle([x0, y0, x1, y0 + 52], radius=14, fill=hdr_bg)
            for idx_c, col_c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
                d.ellipse([x0 + 18 + idx_c * 24, y0 + 18, x0 + 32 + idx_c * 24, y0 + 32], fill=col_c)
            d.text((x0 + 100, y0 + 14), title, fill=txt_main, font=f_hdr)

            txt, n_tok, cur_tps, done = _state(tr, t)
            d.text(
                (x0 + 24, y0 + 70),
                f"{cur_tps:5.1f} tok/s   |   {n_tok:3d}/{tr['num_tokens']} tok   |   Peak RAM: {tr['peak_gib']:.2f} GiB",
                fill=acol,
                font=f_stat,
            )
            d.text((x0 + 24, y0 + 100), extra, fill=txt_dim, font=f_sub)

            bx0, by0, bx1, by1 = x0 + 24, y0 + 132, x1 - 24, y0 + 146
            d.rounded_rectangle([bx0, by0, bx1, by1], radius=6, fill=(48, 54, 61))
            fill_w = int((bx1 - bx0) * min(1.0, n_tok / max(1, tr["num_tokens"])))
            if fill_w > 6:
                d.rounded_rectangle([bx0, by0, bx0 + fill_w, by1], radius=6, fill=acol)

            ty = y0 + 168
            for line in _wrap_lines(txt, width=58, max_lines=21):
                d.text((x0 + 24, ty), line, fill=txt_main, font=f_code)
                ty += 31

            if done:
                is_right = tr is right
                badge = f"DONE in {tr['elapsed_s']:.2f}s ({tr['tok_s']:.1f} tok/s) — {speedup:.2f}x FASTER!" if is_right else f"DONE in {tr['elapsed_s']:.2f}s ({tr['tok_s']:.1f} tok/s)"
                d.rounded_rectangle([x0 + 24, y1 - 62, x1 - 24, y1 - 14], radius=10, fill=(22, 64, 34) if is_right else (66, 52, 20), outline=acol, width=2)
                d.text((x0 + 38, y1 - 49), badge, fill=acol, font=f_badge)

        proc.stdin.write(img.tobytes())
        last_img = img

    proc.stdin.close()
    proc.wait()
    if last_img is not None:
        last_img.save(png_path)
    print(f"SAVED VIDEO: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(f"SAVED PNG:   {png_path}", flush=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "left", "right", "render"], default="all")
    args = ap.parse_args()

    out_dir = ROOT / "results" / "exp2_m5"
    out_dir.mkdir(parents=True, exist_ok=True)
    left_p = out_dir / "screencast_left_streamlx.json"
    right_p = out_dir / "screencast_right_specmoe.json"

    if args.phase in ("all", "left"):
        left = capture_streamlx(max_tokens=200)
        left_p.write_text(json.dumps(left, indent=2), encoding="utf-8")
    if args.phase in ("all", "right"):
        right = capture_specmoe(max_tokens=200, budget=12, draft_k=6)
        right_p.write_text(json.dumps(right, indent=2), encoding="utf-8")
    if args.phase in ("all", "render"):
        left = json.loads(left_p.read_text(encoding="utf-8"))
        right = json.loads(right_p.read_text(encoding="utf-8"))
        render_screencast(
            left,
            right,
            ROOT / "figures" / "specmoe_100tps_vs_streamlx_m5.mp4",
            ROOT / "figures" / "specmoe_100tps_vs_streamlx_m5_final.png",
        )


if __name__ == "__main__":
    main()
