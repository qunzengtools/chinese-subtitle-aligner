#!/usr/bin/env python3
"""Chinese subtitle line breaking on top of character-level timings.

Engine-agnostic: Qwen3-ForcedAligner, FunASR fa-zh, or any other forced
aligner only has to emit character timings as JSON:

    [{"char": "台", "start": 0.00, "end": 0.18, "display": true}, ...]

``display=False`` marks manuscript punctuation that movie-style subtitles
do not show (，。；：、 etc.).  Those characters still take part in the
breaking *decision* -- a deleted 。 is a forced sentence break and a
deleted ， is a strongly preferred break -- they just contribute no
display width and never appear in the cue text.  Cleaning punctuation
before breaking (the old pipeline) threw that information away and
produced mechanical 14-char fills that merged sentences and split words.

Breaking is dynamic programming.  Cost terms:
  - width over the limit: forbidden, unless a single protected token
    (e.g. a long model name) cannot fit at all
  - crossing a sentence boundary (。？！；) inside one cue: forbidden
  - protected tokens are never split: X-100, Y-200, Model-30, 2030, 3.5%,
    and English phrases with spaces ("Blue River")
  - breaking inside a segmented word (``word_spans``, e.g. from jieba):
    heavily penalised, so 社區/人員/供水/設備 stay intact
  - breaking after clause punctuation (，、：) or at a long pause: rewarded
  - a cue starting with a function word （的/了/和/與...) or ending with
    one: penalised
  - short stub lines (<4 width) penalised unless the sentence itself ends
  - cue duration outside 0.8-4.5 s: penalised
Lines may be shorter than the limit: a short line beats a split word or
a merged sentence.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# Tokens that must stay on one line: model names, numbers, percentages.
PROTECTED_RE = re.compile(
    r"[A-Za-z]+(?:[-/][A-Za-z0-9]+)+"      # X-100, Y-200, Model-30, km/h
    r"|\d+(?:[.,]\d+)?%?"                  # 2026, 3.5, 14%
    r"|[A-Za-z]{2,}"                       # NATO, Aster
)
SENTENCE_PUNCT = set("。！？；")
CLAUSE_PUNCT = set("，、：")
CLOSING_PUNCT = set("」』）】》”’")
OPENING_PUNCT = set("「『（【《“‘")
# A cue should not start with these (的 worst); weak ones often start a
# natural clause （在基輔…), so they only get a mild penalty.
FUNC_INITIAL_STRONG = set("的了和與及或而把被讓給")
FUNC_INITIAL_WEAK = set("是就也都還又再在從對向跟")
FUNC_FINAL = set("的和與及或而把被在從對向跟讓給")


@dataclass
class CharTiming:
    char: str
    start: float
    end: float
    display: bool = True


@dataclass
class Cue:
    text: str
    start: float
    end: float
    start_idx: int = -1   # index into the timings list, inclusive
    end_idx: int = -1     # index into the timings list, exclusive


def char_width(ch: str, ascii_width: float = 0.5) -> float:
    if ch.isascii() and (ch.isalnum()):
        return ascii_width
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 1.0
    return ascii_width


def _protected_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in PROTECTED_RE.finditer(text)]


def _break_allowed(pos: int, spans: list[tuple[int, int]], text: str = "") -> bool:
    """A break before index ``pos`` is allowed unless it cuts a token
    or sits next to a space (keeps e.g. "Blue River" on one line)."""
    if text and 0 < pos < len(text) and (text[pos] == " " or text[pos - 1] == " "):
        return False
    return all(not (s < pos < e) for s, e in spans)


def _boundary_kind(items: list[CharTiming], pos: int) -> str | None:
    """Classify a break before ``pos`` by the punctuation just before it.

    Scans back over closing punctuation so 。」/？》 still count.
    Returns 'sentence', 'clause', or None.
    """
    k = pos - 1
    while k >= 0 and items[k].char in CLOSING_PUNCT:
        k -= 1
    if k < 0:
        return None
    ch = items[k].char
    if ch in SENTENCE_PUNCT:
        return "sentence"
    if ch in CLAUSE_PUNCT or ch == "…":
        return "clause"
    return None


def break_lines(
    timings: list[CharTiming],
    max_width: float = 14.0,
    ascii_width: float = 0.5,
    min_dur: float = 0.8,
    max_dur: float = 4.5,
    word_spans: list[tuple[int, int]] | None = None,
) -> list[Cue]:
    """Break timings into cues.

    ``word_spans`` are (start, end) index pairs into ``timings`` for
    segmented words of length >= 2; breaking inside one is heavily
    penalised.  Indices must refer to the list as passed in (leading /
    trailing display spaces are not expected; a space inside an English
    phrase is fine).
    """
    items = list(timings)
    if not items:
        return []
    text = "".join(t.char for t in items)
    n = len(items)
    spans = _protected_spans(text)
    widths = [char_width(t.char, ascii_width) if t.display else 0.0
              for t in items]
    prefix = [0.0]
    for w in widths:
        prefix.append(prefix[-1] + w)

    # Sentence boundaries: break positions that must be honoured.
    sentence_bounds = {p for p in range(1, n)
                       if _boundary_kind(items, p) == "sentence"}
    # First sentence boundary strictly after i (segment may end there,
    # never beyond it).
    next_bound = [n] * (n + 1)
    nb = n
    for i in range(n, -1, -1):
        next_bound[i] = nb
        if i in sentence_bounds:
            nb = i

    # Clause boundaries inside a cue are allowed but mildly penalised:
    # merging two clauses just to fill 14 chars reads worse than a
    # shorter line that ends at the comma.
    clause_prefix = [0] * (n + 1)
    for p in range(n):
        clause_prefix[p + 1] = clause_prefix[p] + (
            1 if _boundary_kind(items, p) == "clause" else 0)

    # Break positions inside a segmented word.
    word_split_at: set[int] = set()
    for s, e in word_spans or []:
        if e - s >= 2:
            word_split_at.update(range(s + 1, e))

    def valid_start(i: int) -> bool:
        return i == 0 or (items[i].display and _break_allowed(i, spans, text))

    def valid_end(j: int) -> bool:
        # Segment [i, j): j == n, or next cue starts at a display char.
        # Deleted punctuation therefore attaches to the preceding cue,
        # which is exactly where its boundary information belongs.
        return j == n or (items[j].display and _break_allowed(j, spans, text))

    INF = float("inf")
    dp = [INF] * (n + 1)
    nxt = [-1] * (n + 1)
    dp[n] = 0.0

    for i in range(n - 1, -1, -1):
        if not valid_start(i):
            continue
        limit_j = next_bound[i]  # may end at the boundary, not past it
        for j in range(i + 1, limit_j + 1):
            if not valid_end(j):
                continue
            width = prefix[j] - prefix[i]
            single_token = any(s == i and e == j for s, e in spans)
            if width > max_width and not single_token:
                if width > max_width + 4:  # widths only grow
                    break
                continue
            if dp[j] == INF:
                continue
            disp = [k for k in range(i, j) if items[k].display]
            if not disp:
                continue
            first, last = disp[0], disp[-1]
            dur = items[last].end - items[first].start
            kind = _boundary_kind(items, j) if j < n else "sentence"
            cost = 2.4  # prefer fewer cues, all else equal
            # Balance: prefer lines close to the limit, but weakly --
            # a short line is fine if it respects words and clauses.
            cost += ((max_width - min(width, max_width)) / max_width) ** 2 * 1.8
            if width < 4:
                if kind != "sentence":
                    cost += 7.0
                elif i not in sentence_bounds and i != 0:
                    cost += 2.5  # sentence tail stub, e.g. 11 + 3
            elif width < 6 and kind is None:
                cost += 2.5
            # Duration window.
            if dur < min_dur:
                cost += (min_dur - dur) * 3.0
            elif dur > max_dur:
                cost += (dur - max_dur) * 2.5
            # Word integrity.
            if j in word_split_at:
                cost += 12.0
            cost += 0.6 * (clause_prefix[j] - clause_prefix[i + 1])
            # Function-word edges.
            if items[last].char in FUNC_FINAL and kind is None:
                cost += 4.0
            if items[last].char in OPENING_PUNCT:
                cost += 20.0
            # Break quality at j.
            if j < n:
                if kind == "sentence":
                    cost -= 3.0
                elif kind == "clause":
                    cost -= 1.3
                gap = items[j].start - items[last].end
                if gap >= 0.25:
                    cost -= min(gap, 1.2) * 1.8
                nxt_ch = items[j].char
                if nxt_ch in CLOSING_PUNCT or nxt_ch in SENTENCE_PUNCT | CLAUSE_PUNCT:
                    cost += 20.0  # never start a line with closing punct
                elif kind != "sentence":
                    if nxt_ch in FUNC_INITIAL_STRONG:
                        cost += 6.0
                    elif nxt_ch in FUNC_INITIAL_WEAK:
                        cost += 2.5
            total = cost + dp[j]
            if total < dp[i]:
                dp[i] = total
                nxt[i] = j
    if nxt[0] == -1:
        raise ValueError("no valid line breaking found")

    cues: list[Cue] = []
    i = 0
    while i < n:
        j = nxt[i]
        disp = [k for k in range(i, j) if items[k].display]
        cues.append(Cue(
            text="".join(items[k].char for k in disp),
            start=items[disp[0]].start,
            end=items[disp[-1]].end,
            start_idx=i, end_idx=j,
        ))
        i = j
    return cues


def _srt_time(seconds: float) -> str:
    ms = int(round(max(seconds, 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(cues: list[Cue], bridge_gap: float = 0.5) -> str:
    """Render SRT; extend a cue's end toward the next cue when the gap is
    small, so subtitles do not flicker between lines."""
    blocks = []
    for idx, cue in enumerate(cues):
        end = cue.end
        if idx + 1 < len(cues):
            gap = cues[idx + 1].start - end
            if 0 < gap < bridge_gap:
                end = cues[idx + 1].start
        blocks.append(
            f"{idx + 1}\n{_srt_time(cue.start)} --> {_srt_time(end)}\n{cue.text}\n"
        )
    return "\n".join(blocks)


def load_timings(path: Path) -> list[CharTiming]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [CharTiming(str(d["char"]), float(d["start"]), float(d["end"]),
                       bool(d.get("display", True))) for d in data]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="JSON list of {char, start, end[, display]}")
    ap.add_argument("-o", "--output", help="SRT output path (default: stdout)")
    ap.add_argument("--max-width", type=float, default=14.0,
                    help="max display width per line; 14 = 14 Chinese chars")
    ap.add_argument("--ascii-width", type=float, default=0.5)
    args = ap.parse_args(argv)
    cues = break_lines(load_timings(Path(args.input)),
                       max_width=args.max_width, ascii_width=args.ascii_width)
    srt = to_srt(cues)
    if args.output:
        Path(args.output).write_text(srt, encoding="utf-8")
    else:
        sys.stdout.write(srt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
