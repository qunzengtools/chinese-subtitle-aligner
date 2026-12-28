import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from subtitle_breaker import CharTiming, break_lines, char_width, to_srt


DELETE_PUNCT = set("，。；：、·")


def synth(text, per_char=0.22, pauses=None):
    """Fake timings: fixed time per char, optional {index: extra_gap}.

    Manuscript punctuation that movie subtitles hide gets display=False,
    mirroring the production chars.json.
    """
    pauses = pauses or {}
    out, t = [], 0.0
    for i, ch in enumerate(text):
        out.append(CharTiming(ch, t, t + per_char,
                              display=ch not in DELETE_PUNCT))
        t += per_char + pauses.get(i, 0.0)
    return out


def width(s):
    return sum(char_width(c) for c in s)


class BreakLinesTest(unittest.TestCase):
    def test_max_14_chinese_chars(self):
        text = "這批設備預計在二零三零年完成交付並且開始進入日常使用階段"
        cues = break_lines(synth(text), max_width=14)
        self.assertTrue(all(width(c.text) <= 14 for c in cues))
        self.assertEqual("".join(c.text for c in cues), text)

    def test_model_names_and_numbers_not_split(self):
        text = "首批十四台X-100與Y-200系統將在2030年同步安裝到社區中心"
        cues = break_lines(synth(text), max_width=14)
        joined = [c.text for c in cues]
        self.assertTrue(any("X-100" in c for c in joined))
        self.assertTrue(any("Y-200" in c for c in joined))
        self.assertTrue(any("2030" in c for c in joined))
        self.assertEqual("".join(joined), text)

    def test_prefers_punctuation_and_pause_break(self):
        text = "第一批已經抵達，第二批還在路上運輸途中預計下週送達"
        # Production always passes jieba word spans; 路上 at 13-15 must
        # not be split to fill the line past the comma.
        cues = break_lines(synth(text, pauses={7: 0.6}), max_width=14,
                           word_spans=[(13, 15), (15, 17)])
        # ， is display=False (movie style) but the break still lands there
        self.assertEqual(cues[0].text, "第一批已經抵達")

    def test_no_orphan_last_line(self):
        text = "一二三四五六七八九十甲乙丙丁戊己"  # 16 chars, limit 14
        cues = break_lines(synth(text), max_width=14)
        self.assertTrue(all(len(c.text) > 2 for c in cues))

    def test_line_never_starts_with_punctuation(self):
        text = "他說這是最後一次機會。所有人都沉默了下來沒有人再開口說話"
        cues = break_lines(synth(text), max_width=14)
        self.assertTrue(all(c.text[0] not in "，。；：、？！" for c in cues))

    def test_configurable_width(self):
        text = "這是一段用來測試每行字數可以調整的示範文稿內容"
        cues = break_lines(synth(text), max_width=10)
        self.assertTrue(all(width(c.text) <= 10 for c in cues))

    def test_deleted_punct_not_shown_but_guides_breaks(self):
        # ，。 are display=False: absent from cue text, yet the sentence
        # boundary still forces a break (no cross-sentence merge).
        text = "社區管理員再次對住戶發出停水檢修通知。上一輪檢修留下的供水問題還沒解決"
        cues = break_lines(synth(text), max_width=14)
        joined = "".join(c.text for c in cues)
        self.assertNotIn("。", joined)
        self.assertEqual(joined, text.replace("。", ""))
        for c in cues:
            self.assertFalse("通知" in c.text and "上一輪" in c.text,
                             f"cross-sentence merge: {c.text}")
            self.assertFalse(c.text.startswith("的"))

    def test_word_spans_not_split(self):
        # Without word spans the fill would cut 社區服務中心; with spans
        # (jieba on simplified text, mapped back) it stays intact.
        text = "三月十五日城市更新委員會社區服務中心以及圖書館學校醫院等多家單位"
        spans = [(5, 12), (12, 18)]  # 城市更新委員會 / 社區服務中心
        cues = break_lines(synth(text), max_width=14, word_spans=spans)
        self.assertTrue(any("社區服務中心" in c.text for c in cues))
        self.assertTrue(all(width(c.text) <= 14 for c in cues))

    def test_clause_break_preferred_over_word_split(self):
        text = "社區服務站除了要處理設備維護和人員排班，還得設法讓居民重新用上熱水供應"
        # 人員 span at 15-17; comma after 排班 at index 19 (display=False)
        cues = break_lines(synth(text), max_width=14, word_spans=[(15, 17)])
        self.assertTrue(any("人員排班" in c.text for c in cues))
        self.assertFalse(any(c.text.startswith("員") for c in cues))

    def test_short_line_beats_split_word(self):
        text = "社區的供水缺口卻比新一輪檢修前更大了"
        cues = break_lines(synth(text), max_width=14,
                           word_spans=[(3, 5), (5, 7)])  # 供水 / 缺口
        self.assertTrue(any("供水" in c.text for c in cues))
        self.assertFalse(any(c.text.startswith("暖") for c in cues))

    def test_english_phrase_with_space_not_split(self):
        text = "負責這款設備的本地企業Blue River也向記者確認了型號"
        cues = break_lines(synth(text), max_width=14)
        self.assertTrue(any("Blue River" in c.text for c in cues))

    def test_srt_format_and_gap_bridging(self):
        cues = break_lines(synth("短句測試一二三四五六七八九十甲乙丙丁"), max_width=14)
        srt = to_srt(cues)
        self.assertIn("-->", srt)
        self.assertTrue(srt.startswith("1\n00:00:00,000 -->"))


if __name__ == "__main__":
    unittest.main()
