#!/usr/bin/env python3
"""Chinese subtitle forced alignment: manuscript + narration -> SRT.

Pipeline (validated 2026-12-27 on a 20m53s Traditional Chinese episode,
486 cues at max width 14):

  1. faster-whisper transcribes the full audio (word timestamps).  This is
     only used to locate paragraph boundaries and as an omission check;
     the manuscript stays the display text.
  2. Paragraph boundaries are snapped to nearby >=0.3s silences and grouped
     into ~60-90s chunks (Qwen3-ForcedAligner accepts up to 5 min, but
     shorter chunks drift less).
  3. Each chunk: manuscript converted Traditional -> Simplified 1:1
     (zhconv) for the alignment layer, Qwen3-ForcedAligner predicts
     character times, times are mapped back onto the original characters.
  4. Movie-style punctuation: display text keeps 《》？！, model hyphens
     and decimal points; ，。；：、 quotes and bracket symbols are hidden
     (display=False) but stay in the timeline so the breaker still forces
     sentence breaks and prefers clause breaks.
  5. Line breaking (subtitle_breaker.py): dynamic programming with jieba
     word spans (segmented on simplified text, mapped back), protected
     model/number/English tokens, pause and function-word costs.

Usage:
  align.py --audio ep.mp3 --text ep.txt --output out/ep.srt
  align.py --rebreak out/ep.chars.json --output out/ep-12.srt --max-width 12
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import wave
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subtitle_breaker import (  # noqa: E402
    FUNC_INITIAL_STRONG,
    FUNC_INITIAL_WEAK,
    CharTiming,
    _boundary_kind,
    break_lines,
    char_width,
    to_srt,
)

DELETE_PUNCT = set("，。；：、·“”‘’（）()")
QWEN_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"
# Example jieba custom words for terms the default dictionary may split.
# Add your own channel terms here.
JIEBA_CUSTOM_WORDS = ["字幕打轴", "强制对齐", "创作者", "视频平台",
                      "标题封面", "播放量", "完播率", "本地化", "配音",
                      "剪辑"]


# ---------------------------------------------------------------- helpers
def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                    encoding="utf-8")


def simp(s: str) -> str:
    import zhconv
    out = zhconv.convert(s, "zh-cn")
    assert len(out) == len(s), (len(out), len(s))
    return out


def key(c: str) -> str:
    return simp(c).lower()


def parse_manuscript(text: str):
    """Return (units, chars): paragraph units (long ones split at sentence
    ends so chunk planning always has boundaries) and the flat list of
    non-whitespace manuscript characters."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:  # single block without blank lines: split by line
        paras = [p.strip() for p in text.splitlines() if p.strip()]
    units = []
    for p in paras:
        n = sum(1 for c in p if not c.isspace())
        if n <= 420:
            units.append(p)
        else:  # ~90s+ paragraph: split into sentence groups
            parts = re.findall(r"[^。？！；]*[。？！；]|[^。？！；]+$", p)
            buf = ""
            for part in parts:
                if buf and sum(1 for c in buf if not c.isspace()) >= 200:
                    units.append(buf)
                    buf = ""
                buf += part
            if buf.strip():
                units.append(buf)
    chars = []
    for u in units:
        chars.extend(c for c in u if not c.isspace())
    return units, chars


def decode_audio(audio_path: Path, wav_path: Path) -> float:
    """Decode any ffmpeg-readable audio to 16kHz mono wav; return duration."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(audio_path),
         "-ac", "1", "-ar", "16000", str(wav_path)],
        check=True)
    with wave.open(str(wav_path)) as wf:
        return wf.getnframes() / wf.getframerate()


def detect_silences(wav_path: Path):
    proc = subprocess.run(
        ["ffmpeg", "-i", str(wav_path),
         "-af", "silencedetect=noise=-35dB:d=0.25", "-f", "null", "-"],
        capture_output=True, text=True)
    starts = [float(x) for x in
              re.findall(r"silence_start: ([\d.]+)", proc.stderr)]
    ends = [(float(a), float(b)) for a, b in re.findall(
        r"silence_end: ([\d.]+) \| silence_duration: ([\d.]+)", proc.stderr)]
    return [(s, e) for s, (e, _d) in zip(starts, ends)]


def expand_units(units):
    out = []
    for u in units:
        cs = [c for c in str(u["text"]) if not c.isspace()]
        if not cs:
            continue
        start, end = float(u["start"]), max(float(u["end"]), float(u["start"]))
        step = (end - start) / len(cs)
        for i, c in enumerate(cs):
            out.append({"char": c, "start": start + i * step,
                        "end": start + (i + 1) * step})
    return out


def map_units_to_chars(units, orig_chars):
    """Map aligner units (simplified text) onto original characters.
    Unmatched characters (punctuation etc.) are interpolated and counted."""
    eng = expand_units(units)
    sm = SequenceMatcher(a=[key(c) for c in orig_chars],
                         b=[key(x["char"]) for x in eng], autojunk=False)
    assigned, equal, replaced = {}, 0, 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            equal += i2 - i1
            for k in range(i2 - i1):
                assigned[i1 + k] = (eng[j1 + k]["start"], eng[j1 + k]["end"],
                                    "direct")
        elif tag == "replace" and i2 > i1 and j2 > j1:
            replaced += i2 - i1
            start, end = eng[j1]["start"], eng[j2 - 1]["end"]
            step = (end - start) / (i2 - i1)
            for k in range(i2 - i1):
                assigned[i1 + k] = (start + k * step,
                                    start + (k + 1) * step, "replace")
    idx = sorted(assigned)
    if not idx:
        raise ValueError("no characters mapped; manuscript and audio "
                         "probably do not correspond")
    interp = 0
    for i in range(len(orig_chars)):
        if i in assigned:
            continue
        interp += 1
        prev = [j for j in idx if j < i]
        nxt = [j for j in idx if j > i]
        if prev and nxt:
            p, q = prev[-1], nxt[0]
            t0, t1 = assigned[p][1], assigned[q][0]
            gap, pos = q - p - 1, i - p
            step = (t1 - t0) / (gap + 1)
            assigned[i] = ((t0 + (pos - 1) * step, t0 + pos * step, "interp")
                           if step > 0 else (t0, t0, "interp"))
        elif prev:
            t = assigned[prev[-1]][1]
            assigned[i] = (t, t, "interp")
        else:
            t = assigned[nxt[0]][0]
            assigned[i] = (t, t, "interp")
    timings, repairs, prev_end = [], 0, 0.0
    for i, c in enumerate(orig_chars):
        s, e, src = assigned[i]
        if s < prev_end:
            s = prev_end
            repairs += 1
        if e < s:
            e = s
            repairs += 1
        timings.append({"char": c, "start": round(float(s), 3),
                        "end": round(float(e), 3), "src": src})
        prev_end = max(prev_end, e)
    stats = {"chars": len(orig_chars), "engine_chars": len(eng),
             "direct": equal, "replace_mapped": replaced,
             "interpolated": interp, "monotonic_repairs": repairs}
    return timings, stats


def validate_chunk(timings, audio_start, audio_end):
    durs = [t["end"] - t["start"] for t in timings]
    return {
        "first_start_offset_s": round(timings[0]["start"] - audio_start, 3),
        "last_end_gap_s": round(audio_end - timings[-1]["end"], 3),
        "zero_dur": sum(1 for d in durs if d <= 0.001),
        "lt30ms": sum(1 for d in durs if d < 0.03),
        "gt1_5s": sum(1 for d in durs if d > 1.5),
        "max_dur_s": round(max(durs), 3),
        "zero_ratio": round(
            sum(1 for d in durs if d <= 0.001) / len(durs), 4),
    }


# ---------------------------------------------------------------- devices
def resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
    except Exception:
        cuda_ok = False
    if requested == "cuda":
        if not cuda_ok:
            raise SystemExit(
                "--device cuda but torch.cuda.is_available() is False. "
                "Check the GPU reservation in docker-compose.yml and run "
                "the nvidia-smi check from README.md, or use --device cpu.")
        return "cuda"
    if cuda_ok:
        print("[device] CUDA available, using GPU (Qwen bf16, "
              "faster-whisper float16)", flush=True)
        return "cuda"
    print("[device] no CUDA device visible, falling back to CPU "
          "(Qwen bf16, faster-whisper int8). This is much slower; "
          "see README troubleshooting if you expected GPU.", flush=True)
    return "cpu"


def qwen_model_path(models_dir: Path, source: str) -> str:
    """Local dir if already downloaded; download via ModelScope when
    source=modelscope; otherwise return the HF repo id and let
    qwen-asr/transformers download into HF_HOME (point it at the models
    volume, see docker-compose.yml)."""
    local = models_dir / "Qwen3-ForcedAligner-0.6B"
    if (local / "model.safetensors").exists():
        return str(local)
    if source == "modelscope":
        from modelscope import snapshot_download
        print(f"[model] downloading {QWEN_REPO} via ModelScope -> {local}",
              flush=True)
        snapshot_download(QWEN_REPO, local_dir=str(local))
        return str(local)
    print(f"[model] Qwen weights not in {local}; downloading {QWEN_REPO} "
          f"from Hugging Face (HF_HOME={os.environ.get('HF_HOME', 'default')})",
          flush=True)
    return QWEN_REPO


# ---------------------------------------------------------------- pipeline
def transcribe(wav_path, device, whisper_model, models_dir):
    import numpy as np
    from faster_whisper import WhisperModel
    compute = "float16" if device == "cuda" else "int8"
    print(f"[whisper] loading {whisper_model} device={device} "
          f"compute={compute}", flush=True)
    t0 = time.time()
    model = WhisperModel(whisper_model, device=device, compute_type=compute,
                         download_root=str(models_dir / "faster-whisper"))
    with wave.open(str(wav_path)) as wf:
        audio = (np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                 .astype(np.float32) / 32768.0)
    segments, _info = model.transcribe(
        audio, language="zh", beam_size=1, word_timestamps=True,
        vad_filter=False, condition_on_previous_text=False)
    out = []
    for s in segments:
        out.append({"start": s.start, "end": s.end, "text": s.text,
                    "words": [{"word": w.word, "start": w.start, "end": w.end,
                               "probability": w.probability}
                              for w in (s.words or [])]})
    elapsed = round(time.time() - t0, 2)
    print(f"[whisper] {len(out)} segments in {elapsed}s", flush=True)
    del model
    return {"model": f"faster-whisper {whisper_model} {compute} beam1",
            "segments": out, "elapsed_s": elapsed}


def plan_chunks(units, chars, whisper, silences, audio_dur):
    wchars, wtimes = [], []
    for seg in whisper["segments"]:
        for w in seg["words"]:
            cs = [c for c in w["word"] if not c.isspace()]
            if not cs:
                continue
            step = (w["end"] - w["start"]) / len(cs)
            for i, c in enumerate(cs):
                wchars.append(c)
                wtimes.append((w["start"] + i * step,
                               w["start"] + (i + 1) * step))
    sm = SequenceMatcher(a=[key(c) for c in chars],
                         b=[key(c) for c in wchars], autojunk=False)
    approx = [None] * len(chars)
    matched = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            matched += i2 - i1
            for k in range(i2 - i1):
                approx[i1 + k] = wtimes[j1 + k]
    print(f"[plan] manuscript {len(chars)} chars, whisper {len(wchars)} "
          f"chars, exact matched {matched} "
          f"({matched / max(len(chars), 1):.1%})", flush=True)
    if matched < 0.5 * len(chars):
        print("[plan] WARNING: under 50% of the manuscript matched the "
              "recognition. Check that audio and manuscript correspond "
              "(same episode, same version) before trusting the result.",
              flush=True)
    idx = [i for i, a in enumerate(approx) if a]
    for i in range(len(chars)):
        if approx[i]:
            continue
        prev = [j for j in idx if j < i]
        nxt = [j for j in idx if j > i]
        if prev and nxt:
            t = (approx[prev[-1]][1] + approx[nxt[0]][0]) / 2
        elif prev:
            t = approx[prev[-1]][1]
        else:
            t = approx[nxt[0]][0]
        approx[i] = (t, t)

    sil = [(s, e) for s, e in silences if e - s >= 0.3]
    unit_ranges, pos = [], 0
    for u in units:
        n = sum(1 for c in u if not c.isspace())
        unit_ranges.append((pos, pos + n))
        pos += n
    assert pos == len(chars)

    def boundary_time(unit_idx):
        if unit_idx == len(units) - 1:
            return audio_dur, "end", 0.0
        last = unit_ranges[unit_idx][1] - 1
        first_next = unit_ranges[unit_idx + 1][0]
        approx_t = (approx[last][1] + approx[first_next][0]) / 2
        best = None
        for s, e in sil:
            mid = (s + e) / 2
            if abs(mid - approx_t) <= 6.0:
                cand = (abs(mid - approx_t), mid, s, e)
                if best is None or cand[0] < best[0]:
                    best = cand
        if best:
            return (round(best[1], 3),
                    f"silence {best[2]:.2f}-{best[3]:.2f}",
                    round(best[0], 2))
        return round(approx_t, 3), "whisper-approx(no silence<=6s)", None

    bounds = [boundary_time(i) for i in range(len(units))]
    chunks, start_unit, start_t = [], 0, 0.0
    for ui in range(len(units)):
        cut_t = bounds[ui][0]
        dur = cut_t - start_t
        last = ui == len(units) - 1
        next_dur = (bounds[ui + 1][0] - start_t) if not last else dur
        # target ~75s, accept cut at >=60s, force before >105s
        if last or (dur >= 60 and (dur >= 75 or next_dur > 105)):
            chunks.append({
                "chunk": len(chunks) + 1, "unit_start": start_unit,
                "unit_end": ui,
                "char_start": unit_ranges[start_unit][0],
                "char_end": unit_ranges[ui][1],
                "audio_start": round(start_t, 3),
                "audio_end": round(cut_t, 3),
                "boundary_method": bounds[ui][1],
                "snap_dist_s": bounds[ui][2],
            })
            start_unit, start_t = ui + 1, cut_t
    for c in chunks:
        c["chars"] = c["char_end"] - c["char_start"]
        c["dur_s"] = round(c["audio_end"] - c["audio_start"], 2)
    assert chunks[0]["char_start"] == 0
    assert chunks[-1]["char_end"] == len(chars)
    return {"whisper_exact_matched": matched, "whisper_chars": len(wchars),
            "whisper_elapsed_s": whisper["elapsed_s"], "chunks": chunks}


def align_chunks(chars, plan, wav_path, work_dir, device, models_dir,
                 source, force=False):
    import numpy as np
    chunk_dir = work_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for c in plan["chunks"]:
        out = chunk_dir / f"chunk-{c['chunk']:02d}.json"
        if out.exists() and not force:
            print(f"[align] skip done chunk {c['chunk']}", flush=True)
            continue
        todo.append(c)
    if todo:
        import torch
        from qwen_asr import Qwen3ForcedAligner
        t0 = time.time()
        model = Qwen3ForcedAligner.from_pretrained(
            qwen_model_path(models_dir, source),
            dtype=torch.bfloat16,
            device_map="cuda:0" if device == "cuda" else "cpu",
            low_cpu_mem_usage=True)
        load_s = round(time.time() - t0, 2)
        print(f"[align] Qwen3-ForcedAligner loaded in {load_s}s "
              f"device={device}", flush=True)
        with wave.open(str(wav_path)) as wf:
            sr = wf.getframerate()
            audio = np.frombuffer(wf.readframes(wf.getnframes()),
                                  dtype=np.int16)
        for c in todo:
            a_start, a_end = c["audio_start"], c["audio_end"]
            chunk_chars = chars[c["char_start"]:c["char_end"]]
            simp_text = simp("".join(chunk_chars))
            seg_path = chunk_dir / f"chunk-{c['chunk']:02d}.wav"
            seg = audio[int(a_start * sr):int(a_end * sr)]
            with wave.open(str(seg_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(seg.tobytes())
            t1 = time.time()
            results = model.align(audio=str(seg_path), text=simp_text,
                                  language="Chinese")
            infer_s = round(time.time() - t1, 2)
            units = []
            for it in results[0]:
                if isinstance(it, dict):
                    units.append({"text": it.get("text", ""),
                                  "start": float(it.get("start_time", 0)),
                                  "end": float(it.get("end_time", 0))})
                else:
                    units.append({"text": getattr(it, "text", ""),
                                  "start": float(getattr(it, "start_time", 0)),
                                  "end": float(getattr(it, "end_time", 0))})
            timings, stats = map_units_to_chars(units, chunk_chars)
            for t in timings:
                t["start"] = round(t["start"] + a_start, 3)
                t["end"] = round(t["end"] + a_start, 3)
            val = validate_chunk(timings, a_start, a_end)
            meta = {**c, "inference_s": infer_s,
                    "rtf": round(infer_s / max(a_end - a_start, 0.01), 3),
                    "units": len(units), "mapping": stats,
                    "validation": val, "model_load_s": load_s,
                    "device": device}
            save_json(chunk_dir / f"chunk-{c['chunk']:02d}.json",
                      {"meta": meta, "units": units, "timings": timings})
            print(f"[align] chunk {c['chunk']:02d} {a_start:.2f}-{a_end:.2f}s "
                  f"chars {len(chunk_chars)} infer {infer_s}s "
                  f"direct {stats['direct']} interp {stats['interpolated']} "
                  f"first_off {val['first_start_offset_s']} "
                  f"last_gap {val['last_end_gap_s']}", flush=True)
        del model
    timings, metas = [], []
    for c in plan["chunks"]:
        d = json.loads((chunk_dir / f"chunk-{c['chunk']:02d}.json")
                       .read_text(encoding="utf-8"))
        metas.append(d["meta"])
        timings.extend(d["timings"])
    return timings, metas


def build_full_timings(timings):
    """Seam repair, English-phrase space insertion, display flags."""
    seam_repairs = 0
    for i in range(1, len(timings)):
        if timings[i]["start"] < timings[i - 1]["end"]:
            if timings[i - 1]["end"] - timings[i]["start"] <= 0.5:
                timings[i]["start"] = timings[i - 1]["end"]
                seam_repairs += 1
            if timings[i]["end"] < timings[i]["start"]:
                timings[i]["end"] = timings[i]["start"]
    full = []
    for i, t in enumerate(timings):
        full.append({**t, "display": t["char"] not in DELETE_PUNCT})
        # Manuscript whitespace was stripped; restore the space inside an
        # English phrase at a lower->Upper boundary (Fire|Point).
        if (t["char"].islower() and t["char"].isascii()
                and i + 1 < len(timings)
                and timings[i + 1]["char"].isupper()
                and timings[i + 1]["char"].isascii()):
            full.append({"char": " ", "start": t["end"],
                         "end": timings[i + 1]["start"],
                         "src": "space-insert", "display": True})
    return full, seam_repairs


def word_spans(full):
    import jieba
    jieba.setLogLevel(60)
    for w in JIEBA_CUSTOM_WORDS:
        jieba.add_word(w)
    full_text = "".join(t["char"] for t in full)
    # Traditional segmentation splits common words; segment the 1:1
    # simplified text and map spans back by index.
    return [(s, e) for _w, s, e in jieba.tokenize(simp(full_text))
            if e - s >= 2]


def break_and_validate(full, max_width, silences=None):
    spans = word_spans(full)
    char_timings = [CharTiming(t["char"], t["start"], t["end"],
                               t.get("display", True)) for t in full]
    cues = break_lines(char_timings, max_width=max_width, word_spans=spans)
    widths = [sum(char_width(c) for c in cue.text) for cue in cues]
    clean = [t for t in full if t.get("display", True)]
    deleted = Counter(t["char"] for t in full if not t.get("display", True))
    break_positions = {c.end_idx for c in cues[:-1]}
    word_splits = ["".join(t["char"] for t in full[s:e])
                   for s, e in spans
                   if any(s < p < e for p in break_positions)]
    func_initial = FUNC_INITIAL_STRONG | FUNC_INITIAL_WEAK
    val = {
        "cues": len(cues),
        "first_start": cues[0].start if cues else None,
        "last_end": cues[-1].end if cues else None,
        "max_width_limit": max_width,
        "max_width": max(widths) if widths else 0,
        "mean_width": round(statistics.mean(widths), 2) if widths else 0,
        "over_width": sum(1 for w in widths if w > max_width),
        "overlaps": sum(1 for a, b in zip(cues, cues[1:])
                        if b.start < a.end),
        "nonmonotonic": sum(1 for a, b in zip(cues, cues[1:])
                            if b.start < a.start),
        "text_matches_cleaned_manuscript":
            "".join(c.text for c in cues)
            == "".join(t["char"] for t in clean),
        "deleted_punct": dict(deleted),
        "deleted_total": sum(deleted.values()),
        "display_chars": len(clean),
        "full_chars_incl_space": len(full),
        "cross_sentence_merges": sum(
            1 for c in cues
            if any(_boundary_kind(char_timings, p) == "sentence"
                   for p in range(c.start_idx + 1, c.end_idx))),
        "word_split_breaks": len(word_splits),
        "word_split_examples": word_splits[:20],
        "initial_function_word_cues": sum(
            1 for c in cues if c.text and c.text[0] in func_initial),
        "word_spans": len(spans),
        "cue_dur_min": round(min(c.end - c.start for c in cues), 2),
        "cue_dur_max": round(max(c.end - c.start for c in cues), 2),
        "cue_dur_mean": round(
            statistics.mean([c.end - c.start for c in cues]), 2),
    }
    if silences:
        checks = []
        for a, b in zip(cues, cues[1:]):
            cand = [(s, e) for s, e in silences
                    if e - s >= 0.35 and s >= a.end - 0.15
                    and e <= b.start + 0.15]
            if cand:
                s, e = max(cand, key=lambda x: x[1] - x[0])
                checks.append(abs(b.start - e))
        val["pause_onset_checked"] = len(checks)
        val["pause_onset_median_abs_ms"] = (
            round(statistics.median(checks) * 1000) if checks else None)
        val["pause_onset_max_abs_ms"] = (
            round(max(checks) * 1000) if checks else None)
        val["pause_onset_gt500ms"] = sum(1 for x in checks if x > 0.5)
    return cues, val


def write_report(path, val, metas, plan, audio_dur, device):
    total_infer = round(sum(m["inference_s"] for m in metas), 1)
    lines = [
        "# 字幕打轴报告（Qwen3-ForcedAligner）\n",
        f"- 音频 {audio_dur:.2f} 秒，分 {len(metas)} 块对齐，生成 "
        f"**{val['cues']} 条**字幕，每行最大宽度 {val['max_width']}，"
        f"平均宽度 {val['mean_width']}。",
        f"- 断行质量：跨句合并 {val['cross_sentence_merges']} 处，"
        f"分词词内断行 {val['word_split_breaks']} 处，行首虚词 "
        f"{val['initial_function_word_cues']} 条。",
        f"- 首条开始 {val['first_start']:.2f}s，末条结束 "
        f"{val['last_end']:.2f}s；重叠 {val['overlaps']} 处。",
        f"- SRT 文本与原稿按标点规则清理后逐字一致："
        f"{'是' if val['text_matches_cleaned_manuscript'] else '否'}。",
        f"- Qwen 推理总耗时 {total_infer}s，RTF "
        f"{total_infer / max(audio_dur, 0.01):.3f}（device={device}）；"
        f"whisper 定位 {plan['whisper_elapsed_s']}s，与原稿精确匹配 "
        f"{plan['whisper_exact_matched']} 字。",
        "",
        "标点规则：显示保留《》？！、型号连字符、小数点；删除，。；：、"
        "引号、括号符号。删除标点不显示、不占宽，但保留在逐字 JSON 中"
        "（display=false）参与断行决策。",
        f"本期删除 {val['deleted_total']} 个："
        + "，".join(f"`{k}`×{v}" for k, v in sorted(val["deleted_punct"].items()))
        + "。",
        "",
        "| 块 | 音频区间(s) | 字数 | 推理(s) | 首字偏移 | 末字距块尾 | "
        "零时长 | 插值字 | 边界定位 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in metas:
        v = m["validation"]
        lines.append(
            f"| {m['chunk']} | {m['audio_start']:.2f}-{m['audio_end']:.2f} "
            f"| {m['chars']} | {m['inference_s']} | "
            f"{v['first_start_offset_s']} | {v['last_end_gap_s']} | "
            f"{v['zero_dur']} | {m['mapping']['interpolated']} | "
            f"{m['boundary_method']} |")
    if "pause_onset_checked" in val:
        lines += ["",
                  f"长停顿后字幕起点抽查 {val['pause_onset_checked']} 处，"
                  f"与发音起点差中位数 {val['pause_onset_median_abs_ms']}ms，"
                  f"最大 {val['pause_onset_max_abs_ms']}ms，"
                  f">500ms 有 {val['pause_onset_gt500ms']} 处。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- CLI
def run_pipeline(args) -> int:
    audio_path, text_path = Path(args.audio), Path(args.text)
    out_srt = Path(args.output)
    out_dir = out_srt.parent
    stem = out_srt.stem
    work_dir = Path(args.work_dir) if args.work_dir else out_dir / f"{stem}_work"
    models_dir = Path(args.models_dir)
    for d in (out_dir, work_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    text = text_path.read_text(encoding="utf-8")
    units, chars = parse_manuscript(text)
    print(f"[input] manuscript {len(chars)} non-space chars, "
          f"{len(units)} paragraph units", flush=True)

    wav_path = work_dir / "full-16k.wav"
    if wav_path.exists() and not args.force:
        with wave.open(str(wav_path)) as wf:
            audio_dur = wf.getnframes() / wf.getframerate()
        print(f"[audio] reuse {wav_path} ({audio_dur:.2f}s)", flush=True)
    else:
        audio_dur = decode_audio(audio_path, wav_path)
        print(f"[audio] decoded {audio_path.name} -> 16kHz mono, "
              f"{audio_dur:.2f}s", flush=True)
    silences = detect_silences(wav_path)

    whisper_path = work_dir / "whisper.json"
    if whisper_path.exists() and not args.force:
        whisper = json.loads(whisper_path.read_text(encoding="utf-8"))
        print("[whisper] reuse cached transcription", flush=True)
    else:
        whisper = transcribe(wav_path, device, args.whisper_model, models_dir)
        save_json(whisper_path, whisper)

    plan = plan_chunks(units, chars, whisper, silences, audio_dur)
    save_json(out_dir / f"{stem}.chunks.json", plan)
    print(f"[plan] {len(plan['chunks'])} chunks", flush=True)

    timings, metas = align_chunks(chars, plan, wav_path, work_dir, device,
                                  models_dir, args.model_source,
                                  force=args.force)
    assert len(timings) == len(chars)
    assert "".join(t["char"] for t in timings) == "".join(chars)
    full, seam_repairs = build_full_timings(timings)
    save_json(out_dir / f"{stem}.chars.json", full)
    save_json(out_dir / f"{stem}.chars-clean.json",
              [t for t in full if t["display"]])

    cues, val = break_and_validate(full, args.max_width, silences)
    val["seam_repairs"] = seam_repairs
    val["device"] = device
    out_srt.write_text(to_srt(cues), encoding="utf-8")
    save_json(out_dir / f"{stem}.validation.json", val)
    write_report(out_dir / f"{stem}.report.md", val, metas, plan,
                 audio_dur, device)
    print(json.dumps(val, ensure_ascii=False, indent=1))
    print(f"[done] {out_srt} ({val['cues']} cues)", flush=True)
    return 0


def run_rebreak(args) -> int:
    full = json.loads(Path(args.rebreak).read_text(encoding="utf-8"))
    cues, val = break_and_validate(full, args.max_width)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_srt(cues), encoding="utf-8")
    print(json.dumps(val, ensure_ascii=False, indent=1))
    print(f"[done] rebreak -> {out} ({val['cues']} cues, "
          f"max_width={args.max_width})", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="中文文稿+配音强制对齐打轴，输出电影标点风格 SRT")
    ap.add_argument("--audio", help="音频文件 (mp3/wav/m4a 等 ffmpeg 可读格式)")
    ap.add_argument("--text", help="文稿 txt（UTF-8，段落间空行）")
    ap.add_argument("--output", required=True, help="输出 SRT 路径")
    ap.add_argument("--max-width", type=float, default=14.0,
                    help="每行最大显示宽度，中文=1、英文数字空格=0.5（默认 14）")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"],
                    default="auto",
                    help="auto=有 CUDA 用 GPU 否则降级 CPU（默认 auto）")
    ap.add_argument("--whisper-model", default="small",
                    help="faster-whisper 定位模型（默认 small，约 0.5GB）")
    ap.add_argument("--models-dir", default="/data/models",
                    help="模型下载/缓存目录（默认 /data/models）")
    ap.add_argument("--model-source", choices=["hf", "modelscope"],
                    default=os.environ.get("MODEL_SOURCE", "hf"),
                    help="Qwen 权重下载源：hf 或 modelscope（默认读 "
                         "MODEL_SOURCE 环境变量，否则 hf）")
    ap.add_argument("--work-dir",
                    help="中间产物目录（默认输出目录下 <stem>_work）")
    ap.add_argument("--force", action="store_true",
                    help="忽略缓存，重新转录和对齐全部块")
    ap.add_argument("--rebreak", metavar="CHARS_JSON",
                    help="只用已有逐字 JSON 重新断行，不跑对齐")
    args = ap.parse_args(argv)
    if args.rebreak:
        return run_rebreak(args)
    if not args.audio or not args.text:
        ap.error("--audio and --text are required unless --rebreak is used")
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
