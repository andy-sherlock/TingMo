"""源头检查：纠正识别模型标错的词时间（G12 第三批 B、P575）。

依据：pipelines/方案-源头检查-2026-09-27.md §3、§11、§12；实验参照
pipelines/真实测试-全方案-2026-09-27/全流程.py `source_check`。

识别模型遇到停顿或背景音乐时常把停顿后第一个词的开头往前拉
（新西兰片 `All` 被标成 637.72–650.44，用户听到约 650 秒才说）。这里只改词的
开始 / 结束时间，不改文字、不增删、不换顺序；返回**新的一份**，输入原样不动——
识别收据里的原始时间只作复查（§12：修好的时间只生成一次，下游共用这一份）。

对整部片从后往前逐词处理（改完的词成为它前面那个词的「下一个词」）：
  · 规则 A（词时长 > 2 秒）：整段有声 ≥80% 就保留。其余词尾带句末标点的保开头，
    结尾收到「开头 + L」；其余保结尾，开头收到「结尾 − L」。后隔 ≥2 秒且通过人声检查，
    才可把结尾贴到下一个词的开头。
  · 规则 B（孤词）：词长 ≤ 2 秒、后面隔着 ≥2 秒空白、词尾不带句末标点、同一句里连着说
    （词间空隙 < 1 秒）的词不超过 2 个 → 整个词贴到下一个词前面。
  · 规则 B 和规则 A 的跨空档移动都要求原位有声 <30%。词含中日韩字形时，新位还须有声 ≥20%。
  · §11：挪完新开头早于前一个词的开头、或晚于下一个词的开头 → 不挪（会让词序倒退），记下来。
  · L 按拉丁字母每个 0.06 秒、汉字/假名/韩文字形每个 0.18 秒相加，夹在 0.2–0.6 秒。
"""

import copy
import re
import unicodedata

from backend.core.refined_alignment import HAN, HANGUL, KANA

_SENTENCE_END = re.compile(r"""[.?!…。！？．]["'”’)\]」』）】》〉〕］｝]*$""")
_CJK_GLYPH = re.compile("|".join(pattern.pattern for pattern in (HAN, KANA, HANGUL)))
_ENABLE_CJK_RULE_B = True
_LONG_WORD_S = 2.0
_GAP_S = 2.0
_RUN_GAP_S = 1.0
_MAX_LONELY_RUN = 2
_GATE1_ORIG_VOICED = 0.30
_GATE2_NEW_VOICED = 0.20
_LONG_SOUND_VOICED = 0.80
_MIN_VETO_SPAN_S = 0.2
_MIN_CHANGE_S = 0.05


def _normal_length(text: str) -> float:
    latin_count = cjk_count = 0
    for ch in unicodedata.normalize("NFC", str(text)):
        if unicodedata.category(ch) == "Mn":
            continue
        if unicodedata.name(ch, "").startswith("LATIN "):
            latin_count += 1
        elif _CJK_GLYPH.fullmatch(ch):
            cjk_count += 1
    return min(0.6, max(0.2, 0.06 * latin_count + 0.18 * cjk_count))


def _has_cjk_glyph(text: str) -> bool:
    return bool(_CJK_GLYPH.search(unicodedata.normalize("NFC", str(text))))


def _voiced_ratio(voice, start: float, end: float) -> float:
    end = max(end, start + _MIN_VETO_SPAN_S)
    voiced = sum(max(0.0, min(end, b) - max(start, a))
                 for a, b in voice if b > start and a < end)
    # 时间戳相减的浮点误差可能把恰好达到门槛的覆盖率算到门槛以下。
    return round(voiced / (end - start), 9)


def check_word_times(words, voice_intervals):
    """返回 ``(修好的词, 改动记录, 因词序倒退跳过的词)``。

    ``voice_intervals``：人声区间（秒）列表 ``[(开始, 结束), ...]``，来自生产人声地图。
    """
    fixed = copy.deepcopy(list(words))
    voice = [(float(a), float(b)) for a, b in voice_intervals]
    changes, skipped = [], []

    def lonely_run(i):
        count, k = 1, i
        while (k > 0 and not _SENTENCE_END.search(str(fixed[k - 1]["text"]))
               and float(fixed[k]["start"]) - float(fixed[k - 1]["end"]) < _RUN_GAP_S):
            count += 1
            k -= 1
        return count

    for i in range(len(fixed) - 1, -1, -1):
        word = fixed[i]
        start, end = float(word["start"]), float(word["end"])
        nxt = fixed[i + 1] if i + 1 < len(fixed) else None
        prev_end = float(fixed[i - 1]["end"]) if i > 0 else 0.0
        prev_start = float(fixed[i - 1]["start"]) if i > 0 else 0.0
        gap = float(nxt["start"]) - end if nxt else 0.0
        text = str(word["text"])
        ends_sentence = bool(_SENTENCE_END.search(text))
        length = _normal_length(text)

        rule = None
        if end - start > _LONG_WORD_S:
            original_voiced = _voiced_ratio(voice, start, end)
            if original_voiced >= _LONG_SOUND_VOICED:
                continue
            if ends_sentence:
                new_start, new_end, rule = start, start + length, "A-句末保开头"
            else:
                new_start, new_end, rule = max(prev_end, end - length), end, "A-保结尾"
                if nxt and gap >= _GAP_S and original_voiced < _GATE1_ORIG_VOICED:
                    cand_end = float(nxt["start"])
                    cand_start = max(prev_end, cand_end - length)
                    if (not _has_cjk_glyph(text)
                            or _voiced_ratio(voice, cand_start, cand_end) >= _GATE2_NEW_VOICED):
                        new_start, new_end = cand_start, cand_end
        elif nxt and gap >= _GAP_S and not ends_sentence and lonely_run(i) <= _MAX_LONELY_RUN:
            has_cjk = _has_cjk_glyph(text)
            if has_cjk and not _ENABLE_CJK_RULE_B:
                continue
            new_end = float(nxt["start"])
            new_start, rule = max(prev_end, new_end - length), "B-孤词贴后"
            if _voiced_ratio(voice, start, end) >= _GATE1_ORIG_VOICED:
                rule = None
            elif has_cjk and _voiced_ratio(voice, new_start, new_end) < _GATE2_NEW_VOICED:
                rule = None

        if rule and ((nxt and new_start > float(nxt["start"])) or new_start < prev_start):
            skipped.append({"index": i, "word": word["text"], "rule": rule})
            rule = None
        if rule and (abs(new_start - start) > _MIN_CHANGE_S or abs(new_end - end) > _MIN_CHANGE_S):
            word["start"], word["end"] = round(new_start, 3), round(new_end, 3)
            changes.append({"index": i, "word": word["text"], "rule": rule,
                            "old": [start, end], "new": [word["start"], word["end"]]})
    return fixed, changes, skipped


# ── D-2 P148：识别卡住，同一个词连写很多遍 ──
# 真人最多连说 5 遍（「No, no, no, no, no」），09-03 片头卡住是 30 遍。
_STUCK_MIN_REPEATS = 10


def _word_key(text) -> str:
    return re.sub(r"[\W_]+", "", str(text or "")).casefold()


def find_stuck_word_runs(words, min_repeats: int = _STUCK_MIN_REPEATS) -> list:
    """找同一个词连续出现 ≥ min_repeats 遍的串，返回 ``[(开始下标, 结束下标(不含)), ...]``。

    「同一个词」= 去掉标点、不分大小写后相同；纯标点的词不算词，会打断连续。
    """
    runs = []
    start = 0
    for index in range(1, len(words) + 1):
        if index < len(words):
            key = _word_key(words[index].get("text"))
            if key and key == _word_key(words[start].get("text")):
                continue
        if _word_key(words[start].get("text")) and index - start >= min_repeats:
            runs.append((start, index))
        start = index
    return runs
