"""最终显示时间表 —— 字幕排版与时间的唯一作者（G5-1）。

要解决什么
----------
在这个模块出现之前，一条字幕的显示时间有五个作者，谁都能顺手改：
``sentence_splitter`` 会按译文字数凭空分配时间、会把时间压到两位小数；
``subtitler`` 的写出器会把后一条的开始时间往后推、会把空译文截到 6 秒。
四个 bug（P401 挂太久 / P402 一闪而过 / P414 零时长 / P415 上限失效）
的共同来源就是这个——**没有任何一个地方在最后一刻问过「这条字幕人眼能看吗」**。

本模块把那个位置补上，并且只有它一个。

流程（P552 一行一屏）
--------------------
    翻译后 segments → AI 原块校验 / 句末优先对齐
      → 源头一行切分（自然缝优先，>20 字可用中文词缝）
      → 时间补救、短屏合并、平衡重拆、封顶
      → 单行标点渲染、质量记账
      ▼
    list[DisplayEntry]  ← frozen，造出来就改不动
      │
      ├─→ build_srt          只序列化，各自取整
      ├─→ build_ass          只序列化（生产不再调用，只剩测试在用）
      └─→ build_ass_styled   只序列化（所有烧录都走它）

铁律
----
* 原词、词序、词级时间永不改写（R-2）——本模块只读 ``seg.words``，从不回写。
* 显示时间在进入本表之前不得取整（R-15）；取整只发生在写出器序列化那一刻。
* 写出器不得修改任何时间（R-14）——``DisplayEntry`` 是 frozen 的，改了跑不起来。
* 拆屏切点必须落到真实原词边界（R-11）；证明不了就整条不拆、封顶、进质量摘要。
* **标点全程保留，只在最后渲染一次**（P471）。所有判断用带标点的内部文字；
  行长、阅读时间、所有统计一律按渲染后的文字算。补的句号不写回 ``seg.zh``。
"""
from __future__ import annotations

import copy
import functools
import logging
import re
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, fields
from itertools import accumulate, pairwise

from backend.core.refined_alignment import (
    HANGUL, align_opcodes, aligned_token_indices, has_unspaced_script, korean_words_joined,
    owned_source_tokens, source_token_spans)
from backend.core.sentence_groups import _is_suspicious_period
from backend.core.sound_map import _merge_voice_intervals

_log = logging.getLogger(__name__)

# ── 产品数值 ────────────────────────────────────────────────────
MIN_DISPLAY_S = 0.84   # 最短显示的**补救目标**；补救用尽仍不足的照常交付并记账（P468）
MAX_DISPLAY_S = 7.00   # 每屏最长 7 秒；只有一个窄例外：_long_screen_allowed 放行的屏（贴 long_ok 标签，写出器放行）
MAX_ZH_CHARS = 16      # sentence_splitter 的 AI 断句触发门槛；保持接口不变
LINE_MAX_HAN = 16      # 单屏目标：汉字个数，不含标点、英文、数字
READING_CPS = 9.0      # 每秒最多 9 个汉字
READING_CPS_RESCUE = 10.0  # 超过 20 字且常规读速切不开时的兜底上限

_SRT_QUANTUM = 0.001   # SRT 时间戳精度 1 毫秒
_ASS_QUANTUM = 0.01    # ASS 时间戳精度 10 毫秒

_LONG_SILENCE_S = 2.00   # 长静音门槛；合并不得跨越它（否则字幕会被拉过静音区）
_VOCAL_TAIL_PAD_S = 0.4  # P574：人声结束后留一点显示时间
_MERGE_JOINER = " "      # 合并两条字幕时的连接符
SPLIT_MARK = "\x1f"      # AI 断句的断点记号（P475），**只在这里定义**。观众看不到：Python 把它当空白
                         # （isspace / strip / split 都认），按空白处理的断行逻辑原样生效；`_render_line` 第一步删掉。
_UNTRANSLATED_PREFIX = "【未翻译】"
_FAILED_MARKER = "[翻译失败]"
_MAP_SEARCH_SPAN = 2     # 时间锚点最多挪几个词。挪得越远，切点与语音越不贴。

# 句末标点优先，其次逗号类。两份正则曾分散在 sentence_splitter 与 subtitler，
# 且 subtitler 那份含英文句号 `.`，会在 "3.5" 的小数点后断开（④ 人工读 #3）。
# 合并时采用不含英文句号的一份。
_SENT_END = re.compile(r"[。！？!?]")
# G12 第三批 B（排版 §15.3）：书名号《…》里面的逗号不当拆屏点（后面紧跟「》」且中间没有「《」的不算）。
_COMMA = re.compile(r"[，,；;、：:…—](?![^《]*》)")

_FULL_WIDTH_ZH_PUNCT = "—…“”‘’·"
"""「— … “ ” ‘ ’ ·」Unicode 标为宽度不定，中文字幕里按全角计 1（奈飞口径）。"""

_ZH_CLOSERS = "”’）》」』】〕］"
_TRAILING_CLOSERS = _ZH_CLOSERS + "\"')]"
_CLOSER_CLASS = re.escape(_TRAILING_CLOSERS)
_NO_LINE_START = "，,。.！!？?、；;：:…—%）)》」』】〕］]”’\"'"
_OPENERS = "“‘（(《「『【〔［["
_HAN = "㐀-鿿豈-﫿"

# P469：英文原文里的句子线索
_EN_SENTENCE_END = re.compile(r"[.?!][\"')\]]*\s*$")
_EN_WORD = re.compile(r"[A-Za-z][A-Za-z']*")
_SOFT_TAIL = "，,、；;：:"

# ── G12 第三批 B：换屏对位 + 一行优先（方案-排版换屏对位 §3、§11–§15；实验参照
#    pipelines/复查-第26与第2件/ faithful、r1_align、cap_narrow、run_oneline_pref、
#    hanbreak、断点考卷、d5_wrap、d3_threeline、a7_fix）───────────────────────────
# 改动 1：逗号处在比例位置前后各 5 个英文词里找路标（标点优先，再 ≥0.45 秒停顿；考卷实验定的数）
_ANCHOR_SPAN = 5
_ANCHOR_PAUSE_S = 0.45
_EN_ANCHOR_PUNCT = re.compile(r"[,.;:?!…—–-][\"'”’)\]]*$")
_EN_PERIOD_END = re.compile(r"[.?!][\"'”’)\]]*$")
_EN_TRAILING_PUNCT = re.compile(r"[.!?,;:…—]+[\"')\]]*$")
# §15.1：句号那一刀先按润色文的句号配；每一对的位置占比差不超过 0.25 才用
_POLISH_PAIR_TOL = 0.25
_POLISH_HAN_SKIP = re.compile(r"[\s\x1f，,。．.！!？?、；;：:…—\-“”‘’\"'（）()《》「」『』【】]")
# 改动 4（7 秒窄例外「乙」，记录 27–30）：词时间可信 且 每个逗号切下去都碎 → 不受 7 秒限制（30 秒≈不限）
_TRUST_WORD_MAX_S = 2.0      # 与 sound_map._GAP_MINIMUM 同一个数
_TRUST_GAP_MAX_S = 2.0
_NARROW_CAP_S = 30.0
_FRAGMENT_UNITS = 6
_FILLER_MAX_UNITS = 4        # ≤4 字（语气词、短回应）才按现行做法并进邻句（决定 4「语气词 A」）
# 中文词缝：虚词不和它抓住的词分开；新短语开头优先
_NO_BREAK_AFTER = ("给", "把", "跟", "在", "被", "对", "向", "往", "从", "为", "让", "和", "与", "比",
                   "能", "会", "要", "想", "可以", "应该", "很", "最", "太", "非常",
                   "这", "那", "这个", "那个")
_NO_BREAK_BEFORE = frozenset("的了着过们吗呢吧啊呀得地")
_PHRASE_HEAD_TAGS = ("p", "d", "c", "v", "t", "vn", "ad")


_JIEBA = None
_JIEBA_FAILED = False


def _jieba():
    """分词工具 jieba，首次用时加载；加载失败只记一次日志，以后都不再用（排版 §14.3）。"""
    global _JIEBA
    if _JIEBA is None and not _JIEBA_FAILED:
        try:
            import jieba
            jieba.setLogLevel(logging.ERROR)
            _JIEBA = jieba
        except Exception as exc:  # noqa: BLE001  加载失败则只尝试自然断点
            _jieba_failed(exc)
    return _JIEBA


def _jieba_failed(exc) -> None:
    """分词工具不可用时只用自然缝；不能安全拆开的长屏保留并记账。"""
    global _JIEBA, _JIEBA_FAILED
    _JIEBA = None
    if not _JIEBA_FAILED:
        _log.warning("分词工具不可用，排轴只尝试自然断点：%r", exc)
    _JIEBA_FAILED = True
    _jieba_bounds.cache_clear()
    _jieba_tokens.cache_clear()
    _pos_tags.cache_clear()


@functools.lru_cache(maxsize=None)
def _jieba_bounds(text: str) -> frozenset:
    """分词工具切出的词缝位置。词典在第一次分词时才加载，出错也退回（确认轮外审）。"""
    jb = _jieba()
    if jb is None:
        return frozenset()
    bounds, pos = set(), 0
    try:
        for word in jb.cut(text):
            pos += len(word)
            bounds.add(pos)
    except Exception as exc:  # noqa: BLE001
        _jieba_failed(exc)
        return frozenset()
    return frozenset(bounds)


@functools.lru_cache(maxsize=None)
def _jieba_tokens(text: str) -> tuple:
    if _jieba() is None:
        return ()
    try:
        return tuple(_jieba().cut(text))
    except Exception as exc:  # noqa: BLE001
        _jieba_failed(exc)
        return ()


@functools.lru_cache(maxsize=None)
def _pos_tags(text: str) -> dict:
    """每个词开头位置的词性；标注出错时退回（不给优先级，不会断到禁止的位置）。"""
    if _jieba() is None:
        return {}
    starts, pos = {}, 0
    try:
        import jieba.posseg as posseg
        for word, flag in posseg.cut(text):
            starts[pos] = flag
            pos += len(word)
    except Exception as exc:  # noqa: BLE001
        _jieba_failed(exc)
        return {}
    return starts


def _phrase_head_tier(text: str, k: int) -> int:
    tag = _pos_tags(text).get(k, "")
    return 6 if tag[:2] in _PHRASE_HEAD_TAGS or tag[:1] in ("p", "d", "c", "v", "t") else 7


def _left_ends_with_no_break_word(left: str) -> bool:
    """断点左边最后一个词（按分词工具的整词比：「机会」不算「会」）在「不许换行」名单里。"""
    tokens = _jieba_tokens(left)
    return bool(tokens) and tokens[-1] in _NO_BREAK_AFTER


class DisplayTimelineError(ValueError):
    """时间表结构无效且无法修复时抛出。

    消息必须带条目序号与时间点，**不得带字幕正文**（⑥ 安全审查）。
    """


@dataclass(frozen=True)
class DisplayEntry:
    """一条最终显示条目。

    frozen=True 不是装饰——它是 R-14「写出器不得修改任何时间」的落地方式。
    下游想改 start/end 会当场抛 FrozenInstanceError，而不是几个月后由用户发现。
    """

    start: float
    end: float
    text: str
    long_ok: bool = False
    """G12 第三批 B（改动 4）：7 秒窄例外放行的屏。只有这种屏允许超过 7 秒，自检认它。"""


@dataclass
class TimelineReport:
    """质量摘要素材。只含条数、序号、时间点，**不含字幕正文**。"""

    below_min_display: list[tuple[int, float, float]] = field(default_factory=list)
    """(条目序号, 开始时间, 时长) —— 补救用尽仍不足 0.84 秒、照常交付的屏（P468）。"""

    shortest_s: float | None = None
    mapping_failed_splits: int = 0
    no_safe_boundary_splits: int = 0
    single_word_over_max: int = 0
    capped_no_legal_cut: list[tuple[int, float, float]] = field(default_factory=list)
    """(条目序号, 开始时间, 原始跨度) —— 切不动且被 7 秒封顶的条目。

    合同 A9：这些条目照常交付，但必须在质量摘要中可见——
    字幕在 7 秒时消失，剩下的话没有字幕。静默交付是不允许的。"""

    half_sentence_screens: list[tuple[int, float]] = field(default_factory=list)
    """(条目序号, 开始时间) —— 屏里有一句说完的话、又挂着另一句的半截，但找不到合法切点（U5）。

    拆、合、重拆都不会**造出**这种屏；它只会原样留下来（原词时间重叠等切不动的情况）。
    以前整条交付、一个数都不记。"""

    ai_cut_sources: dict = field(default_factory=dict)
    """已定位切点的来源、未命中原因，以及退回本地排版的句数。"""

    unsplit_wide_screens: list[tuple[float, int, float]] = field(default_factory=list)
    """(开始秒, 汉字数, 每秒汉字) —— 切点梯子试过、所有级都切不开，保持一行的屏（汉字口径，2026-10-13 起；
    之前是（宽, 读速）的字宽口径）。这些屏汉字>16 或每秒汉字>9，照常交付，但不得静默交付。"""


# ── 对外：唯一入口 ──────────────────────────────────────────────

def build_display_timeline(segments, *, report: TimelineReport | None = None, sound_map=None):
    """单趟生成一行一屏时间表；真实词对位、时间补救、最终渲染各只走一套。"""
    rep = TimelineReport()
    segs = _layout_segments(segments, polish_marks=True)
    voice = _voice_intervals_or_none(sound_map)
    drafts, ai_spans = [], []
    prev_closes_mid = False
    for index, (seg, zh) in enumerate(zip(segs, _internal_zh_texts(segs))):
        made = None
        numbered = getattr(seg, "ai_cut_ids", None) is not None
        if SPLIT_MARK in zh and (numbered or getattr(seg, "ai_cut_words", None) is not None):
            if numbered:
                next_seg_start = float(segs[index + 1].start) if index + 1 < len(segs) else float("inf")
                made = _numbered_sentence_drafts(seg, zh, rep, voice, next_seg_start)
            else:
                made = _ai_sentence_drafts(seg, zh, rep)
            if made is None:
                zh = zh.replace(SPLIT_MARK, "")
            else:
                checked = []
                for a, b, text, words in made:
                    if words and isinstance(words[-1], dict) and _ends_sentence(text):
                        words[-1]["_source_sentence_end"] = True
                    cap = _NARROW_CAP_S if _long_screen_allowed(words, text) else MAX_DISPLAY_S
                    if _han_count(text) <= 18 and b - a <= cap:
                        ai_spans.append((a, b, text))
                        checked.append((a, b, text, words))
                    else:
                        checked.extend(_split_to_fit(a, b, text, words, rep,
                            opens_mid=prev_closes_mid, closes_mid=not _ends_sentence(text)))
                    prev_closes_mid = not _ends_sentence(text)
                made = checked
        if made is None:
            made = _segment_to_drafts(seg, zh, rep, opens_mid=prev_closes_mid)
        drafts.extend(made)
        prev_closes_mid = not _ends_sentence(zh)
    drafts, vocal_tails = _end_when_speech_ends(drafts, voice or ())
    drafts = _repair_times(drafts, rep, ai_spans, vocal_tails=vocal_tails)
    entries = []
    for i, (start, end, text, words) in enumerate(drafts):
        if not _screen_ok(text, _row_opens_mid(drafts, i), _row_closes_mid(drafts[i])):
            rep.half_sentence_screens.append((i + 1, round(start, 3)))
        rendered = _render_line(text)
        if _ladder_needed(rendered, start, end):
            row = (start, _han_count(rendered), _han_speed(start, end, rendered))
            rep.unsplit_wide_screens.append(row)
            _log.info("一行排轴：第 %.2f 秒起仍未能拆开（%d 个汉字，每秒 %.2f 个）", *row)
        entries.append(DisplayEntry(start, end, rendered,
            long_ok=(end - start > MAX_DISPLAY_S + 1e-6 and _long_screen_allowed(words, text))))
    if rep.ai_cut_sources:
        _log.info("AI 刀定时间：%s", rep.ai_cut_sources)
    for i, entry in enumerate(entries, 1):
        if entry.long_ok:
            _log.info("排版 7 秒窄例外：第 %d 屏（%.2f 秒起）显示 %.2f 秒", i, entry.start, entry.end - entry.start)
    if report is not None:
        for f in fields(TimelineReport):
            setattr(report, f.name, getattr(rep, f.name))
    return entries


# ── 一行切分共用工具 ──────────────────────────────────────────

_SPLIT_PUNCT = "，,、；;：:。！？!?…"


def _units(text: str) -> float:
    return _reading_units(_render_line(text))


def _join_breaks(text: str) -> str:
    """把换行去掉并成一行：原来换行前有空格就留一个空格；换行两边都是英文字母/数字也补一个空格
    （否则 long↵english 会粘成 longenglish）；中文之间不加空格。"""
    def fix(m):
        if m.group(0).startswith(" "):
            return " "
        before = text[m.start() - 1:m.start()]
        after = text[m.end():m.end() + 1]
        return " " if before.isascii() and before.isalnum() and after.isascii() and after.isalnum() else ""
    return re.sub(r" ?\n", fix, text).strip()


def _segment_cuts(text: str):
    """返回压平后的文字与自然小句缝，数字内部与双破折号中间不切。"""
    if "\n" in text:
        text = _join_breaks(text)
    cuts = set()
    for i, ch in enumerate(text):
        if ch in _SPLIT_PUNCT or ch == SPLIT_MARK or (ch.isspace() and
                ((i and _is_han(text[i - 1])) or (i + 1 < len(text) and _is_han(text[i + 1])))):
            p = _cut_position(text, i + 1)
            while p < len(text) and text[p].isspace():
                p += 1
            if 0 < p < len(text) and text[:p].strip() and text[p:].strip() and not _cut_forbidden(text, p):
                cuts.add(p)
    return text, sorted(cuts)


def _sentences_of(text: str):
    parts, cur = [], ""
    for ch in text:
        cur += ch
        if ch in "。！？!?":
            parts.append(cur)
            cur = ""
    if cur.strip():
        parts.append(cur)
    return parts


def _piece_ok(piece: str, opens_mid: bool, closes_mid: bool) -> bool:
    """P466（屏里不许「完整句 + 半句」），另加例外：≤4 字的短回应可附在邻句上。"""
    if _screen_ok(piece, opens_mid, closes_mid):
        return True
    sentences = _sentences_of(piece)
    for i, sent in enumerate(sentences):
        if _units(sent) <= _FILLER_MAX_UNITS:
            rest = "".join(sentences[:i] + sentences[i + 1:])
            if rest.strip() and _screen_ok(rest, opens_mid, closes_mid):
                return True
    return False


def _cut_pieces(flat, p, opens_mid, closes_mid):
    """在压平文字第 p 位切开：返回 (左, 右, 两块是否都不拼出「完整句 + 半句」)。"""
    left, right = flat[:p].strip(), flat[p:].strip()
    seam_mid = not _ends_sentence(left)
    return left, right, _piece_ok(left, opens_mid, seam_mid) and _piece_ok(right, seam_mid, closes_mid)


def _han_count(text: str) -> int:
    """汉字口径（用户 2026-10-12 定）：字数 = 中文汉字个数；标点、空格、英文字母、数字、换行都不算。"""
    return sum(1 for ch in text if _is_han(ch))


def _han_speed(start, end, text) -> float:
    """汉字口径的读速：汉字个数 ÷ 显示秒数。**切点梯子用这一份**：要不要进梯子、一刀合不合法、
    `best` 模式的比较键、挑最舒服的一刀。"""
    dur = end - start
    return _han_count(text) / dur if dur > 0 else 0.0


def _ladder_needed(text: str, start, end) -> bool:
    """一屏并成一行后，要不要交给切点梯子：汉字 >16，或每秒汉字 >9。"""
    return _han_count(text) > LINE_MAX_HAN or _han_speed(start, end, text) > READING_CPS + 1e-9


def _screen_reading_speed(start, end, text) -> float:
    """旧测试的字宽读速工具；生产一行规矩使用 _han_speed。"""
    dur = end - start
    return _units(text) / dur if dur > 0 else 0.0


def _cut_ladder(start, end, text, words, opens_mid, closes_mid):
    """旧内部入口的薄包装；源头与测试共用同一套切分，没有事后第二套梯子。"""
    parts = _split_to_fit(start, end, text, words, TimelineReport(),
                          opens_mid=opens_mid, closes_mid=closes_mid)
    return [(a, b, _render_line(t)) for a, b, t, _ in parts] if len(parts) > 1 else None


def _visible_before(flat, p):
    """切点 p 前面第一个看得见的字（跳过 AI 记号和空白）。"""
    q = p - 1
    while q >= 0 and flat[q].isspace():
        q -= 1
    return flat[q] if q >= 0 else ""


def _no_double_line(entries):
    """永不双行的最后一道保险：不管前面哪一步漏了，输出的屏里不许有换行符。"""
    return [e if "\n" not in e.text else DisplayEntry(
        start=e.start, end=e.end, long_ok=e.long_ok,
        text=_join_breaks(e.text))
        for e in entries]


def _ai_cut_word_index(words, refined_text, pair):
    """从唯一的相邻词对或字片段定位原词开头，找不到再从润色文对齐换回。"""
    if pair is None:
        return None, "没写词"
    texts = [_w_text(w) for w in words]
    characters = any(map(has_unspaced_script, (refined_text, *pair, *texts)))
    return _match_ai_cut(words, texts, refined_text, pair, characters=characters)


def _match_ai_cut(words, texts, refined_text, pair, *, characters):
    raw, owner = owned_source_tokens(texts, characters=characters)
    check_time = characters or HANGUL.search(refined_text or "")
    before, after = ([side] for side in pair)
    if characters:
        before, after = ([t for t, _ in source_token_spans(side, characters=True)] for side in pair)
    if not before or not after:
        return None, "找不到"

    def starts_word(i):
        if not 0 < i < len(raw):
            return False
        distance = owner[i] - owner[i - 1]
        return distance == 1 if characters else distance > 0

    def matches(stream, i):
        return (i >= len(before) and stream[i - len(before):i] == before
                and stream[i:i + len(after)] == after)

    hits = [i for i in range(1, len(raw)) if starts_word(i) and matches(raw, i)]
    if len(hits) > 1:
        return None, "重复"
    if hits:
        k = owner[hits[0]]
        return (None, "找不到") if check_time and _word_time_bad(words, k) else (k, "原词")

    ref = [t for t, _ in source_token_spans(refined_text, characters=characters)]
    opcodes = align_opcodes(raw, ref)
    if not characters and korean_words_joined(refined_text, raw, ref, opcodes):
        return _match_ai_cut(words, texts, refined_text, pair, characters=True)
    if opcodes is None:
        return None, "找不到"
    hits = [i for i in range(1, len(ref)) if matches(ref, i)]
    if len(hits) > 1:
        return None, "重复"
    if not hits:
        return None, "找不到"
    cut = hits[0]
    to_raw = {j: i for i, j in aligned_token_indices(opcodes)}
    i = to_raw.get(cut)
    if i is None and characters:
        # 假名改成汉字后，换字块可能长短不一（おさだ → 尾崎）。
        # 刀前末字对得上且紧贴换字块开头时，才用它后面的原词。插入字没有原词可用。
        left = to_raw.get(cut - 1)
        if (left is not None and raw[left] == ref[cut - 1] and any(
                tag == "replace" and i1 == left + 1 and j1 == cut
                for tag, i1, _i2, j1, _j2 in opcodes)):
            i = left + 1
    if i is None or not starts_word(i) or (check_time and _word_time_bad(words, owner[i])):
        return None, "找不到"
    return owner[i], "润色换回"


def _ai_sentence_drafts(seg, zh, rep: TimelineReport):
    """D1 + D10：AI 切过的句子，每一刀落在刀后词开口的那一刻。

    找到词的刀留下；没找到的那一刀用程序现有的猜法（`_ratio_index` + `_anchor_indices`），
    只在左右两把已找到的刀之间的原词里猜。猜不出、或刀的顺序不对 → 返回 None，整句退回。"""
    pieces = zh.split(SPLIT_MARK)
    words = list(getattr(seg, "words", None) or [])
    refined = getattr(seg, "text", "") or ""
    check_time = (has_unspaced_script(refined) or HANGUL.search(refined)
                  or any(has_unspaced_script(_w_text(w)) for w in words))
    count = rep.ai_cut_sources
    found = []
    for k in range(1, len(pieces)):
        pair = seg.ai_cut_words.get(_cut_key(SPLIT_MARK.join(pieces[:k])))
        j, src = _ai_cut_word_index(words, refined, pair)
        if j is not None and not 0 < j < len(words):
            j, src = None, "找不到"
        count[src] = count.get(src, 0) + 1       # 没找到的也记（没写词 / 找不到 / 重复），C18
        found.append(j)
    cuts = list(found)
    for k, j in enumerate(found):
        if j is not None:
            continue
        left = max([found[i] for i in range(k) if found[i] is not None], default=0)
        right = min([found[i] for i in range(k + 1, len(found)) if found[i] is not None], default=len(words))
        li = max([i + 1 for i in range(k) if found[i] is not None], default=0)
        ri = min([i + 1 for i in range(k + 1, len(found)) if found[i] is not None], default=len(pieces))
        zh_sub = "".join(pieces[li:ri])
        zh_pos = len("".join(pieces[li:k + 1]))
        sub = words[left:right]
        guess = None
        if len(sub) >= 2 and 0 < zh_pos < len(zh_sub):
            base = max(1, min(len(sub) - 1, _ratio_index(zh_sub, zh_pos, len(sub))))
            guess = next((c for c in _anchor_indices(sub, base) if 0 < c < len(sub)
                          and not (check_time and _word_time_bad(words, left + c))), None)
        cuts[k] = None if guess is None else left + guess
        if guess is not None:
            count["程序猜"] = count.get("程序猜", 0) + 1
    if any(j is None for j in cuts) or cuts != sorted(set(cuts)):
        count["整句退回"] = count.get("整句退回", 0) + 1
        return None
    bounds = [0] + cuts + [len(words)]
    starts = [float(seg.start)] + [float(_word_start(words[j])) for j in cuts]
    return [(starts[n], float(seg.end) if n == len(pieces) - 1 else starts[n + 1],
             pieces[n].strip(), words[bounds[n]:bounds[n + 1]])
            for n in range(len(pieces))]


def _numbered_sentence_drafts(seg, zh, rep, voice, next_seg_start):
    """编号指向右侧原词。保住有效编号，只在两侧已定位的切点之间补缺。"""
    pieces = zh.split(SPLIT_MARK)
    words = seg.words
    starts = [float(_word_start(w)) for w in words]
    end = float(seg.end)
    # (右侧中文分片下标，右侧原词下标，该分片开始秒数)
    anchors = [(0, 0, float(seg.start))]
    ids = [seg.ai_cut_ids.get(pos) for pos in accumulate(_cut_key(p) for p in pieces[:-1])]
    reported = [j for j in ids if type(j) is int and 0 < j < len(words)]
    if reported != sorted(set(reported)):
        # 同一词缝不能代表两刀。互相矛盾时无法判定哪一刀可信。
        ids = [None] * len(ids)
    counts = rep.ai_cut_sources
    for i, j in enumerate(ids, 1):
        last_piece, last_word, last_time = anchors[-1]
        if not (type(j) is int and last_word < j < len(words) and not _word_time_bad(words, j)
                and float(_word_end(words[j - 1])) <= starts[j] <= float(_word_end(words[j]))):
            continue
        right_fits = end - starts[j] >= 0.8 * (len(pieces) - i) - 1e-9
        if not right_fits:
            if i != len(pieces) - 1:
                continue
            if starts[j] >= end or (
                    next_seg_start - starts[j] < MIN_DISPLAY_S - 1e-9
                    and not _has_vad_silence(float(_word_end(words[j - 1])), starts[j], voice)):
                # 无法延长的尾屏并回本句，真静音后的尾词保留开口时间。
                pieces[-2:] = ["".join(pieces[-2:])]
                reason = "局部退回" if len(pieces) > 1 else "整句退回"
                counts[reason] = counts.get(reason, 0) + 1
                continue
        if starts[j] - last_time >= 0.8 * (i - last_piece) - 1e-9:
            anchors.append((i, j, starts[j]))
    anchors.append((len(pieces), len(words), end))

    # 每条记录同时保留中文、词和时间的位置，局部退回时仅拼回两侧有效编号之间的分片。
    bounds = []
    numbered = len(anchors) - 2
    long_sentence = _han_count(zh) > MAX_ZH_CHARS
    if numbered:
        counts["原词编号"] = counts.get("原词编号", 0) + numbered
    if numbered < len(pieces) - 1:
        # 先看整句，包括恰好落在已定位编号前的停顿。跨停顿的句子不适用路线 A。
        gaps = [(j, float(_word_end(words[j - 1])), starts[j]) for j in range(1, len(words))
                if not _word_time_bad(words, j) and starts[j] - float(_word_end(words[j - 1])) >= 0.20 - 1e-9]
        voice_spans = [(max(seg.start, a), min(end, b)) for a, b in (voice or ())
                       if a < end and seg.start < b]
        continuous = not gaps and not any(a - b >= 0.20 - 1e-9 for (_, b), (a, _) in pairwise(voice_spans))
    for (i, lo, start), (k, hi, stop) in pairwise(anchors):
        bounds.append((i, lo, start))
        if k == i + 1:
            continue
        if not long_sentence and len(pieces) == 2:
            # 短尾可能不足0.8秒，仍要等长静音后的原词真正开口才交给原有短屏补救。
            restarts = [(b, j) for j, a, b in gaps if start < b < stop and _has_vad_silence(a, b, voice)]
            if len(restarts) == 1:
                t, j = restarts[0]
                bounds.append((i + 1, j, t))
                counts["静音后原词"] = counts.get("静音后原词", 0) + 1
                continue
        if long_sentence and continuous:
            spans = [(max(start, a), min(stop, b)) for a, b in voice_spans if a < stop and start < b]
            cuts = _continuous_voice_cuts(start, stop, pieces[i:k], spans) if (words or spans) else None
            if cuts is not None:
                bounds.extend((n, bisect_left(starts, t, lo, hi), t) for n, t in enumerate(cuts, i + 1))
                counts["人声比例"] = counts.get("人声比例", 0) + len(cuts)
                continue
        if numbered:
            counts["局部退回"] = counts.get("局部退回", 0) + k - i - 1
            continue
        counts["整句退回"] = counts.get("整句退回", 0) + 1
        return None
    bounds.append(anchors[-1])
    return [(a, b, "".join(pieces[i:k]).strip(), words[lo:hi])
            for (i, lo, a), (k, hi, b) in pairwise(bounds)]


def _continuous_voice_cuts(start, end, pieces, spans):
    """连续长句兜底。按汉字（纯外文用阅读单位）的比例分配有效人声时长。"""
    dwell = min(MIN_DISPLAY_S, (end - start) / len(pieces))
    if dwell < 0.8 - 1e-9:
        return None
    spans = spans or [(start, end)]
    clock = list(accumulate((b - a for a, b in spans), initial=0.0))
    weights = [_han_count(p) or max(0.5, _units(p)) for p in pieces]
    total_weight = sum(weights)
    cuts, previous = [], start
    for i, weight in enumerate(accumulate(weights[:-1]), 1):
        elapsed = clock[-1] * weight / total_weight
        j = bisect_left(clock, elapsed) - 1
        t = spans[j][0] + elapsed - clock[j]
        # 小于0.20秒的短息仍可吸附到附近的复声点，保持每屏有阅读时间。
        t = min((a for a, _ in spans[1:] if abs(a - t) <= 0.4), key=lambda a: abs(a - t), default=t)
        previous = min(end - dwell * (len(pieces) - i), max(previous + dwell, t))
        cuts.append(previous)
    return cuts


def _layout_voice_intervals(sound_map):
    """兼容旧复验脚本：缺图时返回空序列。"""
    return _voice_intervals_or_none(sound_map) or []


def _voice_intervals_or_none(sound_map):
    """人声样本按地图采样率转秒。空列表表示全片未检出人声，None 表示缺少有效地图。"""
    if not isinstance(sound_map, dict) or sound_map.get("map_status") not in ("ok", "ready"):
        return None
    rate = sound_map.get("sampling_rate")
    if type(rate) is not int or rate <= 0:
        return None
    try:
        samples = [
            item if isinstance(item, dict) else {"start_sample": item[0], "end_sample": item[1]}
            for item in sound_map["intervals"]
        ]
        return [(float(a), float(b)) for a, b in _merge_voice_intervals(samples, rate) if a < b]
    except (TypeError, ValueError, KeyError, IndexError, OverflowError):
        return None


def _has_vad_silence(start, end, voice):
    """这道原词缝里是否有连续 1.5 秒无人声。声图缺失时无法确认静音。"""
    threshold = 1.5 - 1e-9
    if voice is None or end - start < threshold:
        return False
    first = bisect_right(voice, start, key=lambda interval: interval[1])
    for i in range(first, len(voice)):
        a, b = voice[i]
        if a >= end:
            break
        if a - start >= threshold:
            return True
        start = max(start, b)
    return end - start >= threshold


def _vocal_tail_end(start, end, next_start, text, words, voice_starts, voice_ends):
    # 用原始词尾看是否真有长尾。D14 跳过远处的可疑词后，也会制造一个看似很长的空档，
    # 那些屏已有专门的旧处理。正时长的词仍是保护边界，不能被漏检的地图截断。
    limit = min(end, next_start) if next_start is not None else end
    if limit <= start or (words and end - float(_word_end(words[-1])) < _LONG_SILENCE_S):
        return None
    word_end = max((float(_word_end(w)) for w in words), default=start)
    word_end = max(start, word_end)
    if end - word_end < _LONG_SILENCE_S or word_end > limit:
        return None

    first = bisect_right(voice_ends, start)
    last = bisect_left(voice_starts, limit) - 1
    if first <= last and next_start == limit <= voice_ends[last]:
        # 下一句可以比字幕先开口。当前词结束后已有长静音、该段又紧贴并跨过下一屏时，
        # 这段人声归给下一屏；连续说到边界的长音不满足这个条件。
        previous_voice_end = voice_ends[last - 1] if last > first else start
        if (limit - voice_starts[last] <= _ANCHOR_PAUSE_S
                and voice_starts[last] - max(word_end, previous_voice_end) >= _LONG_SILENCE_S):
            last -= 1
    if first <= last:
        # 一屏可跨几段有人声的区间。用最后一段收尾，保住后续仍在说的话。
        # 远处才检出人声时认不准归属，保留到该屏的边界。
        spoken_end = voice_ends[last]
        if voice_starts[first] > start + _ANCHOR_PAUSE_S or end - spoken_end < _LONG_SILENCE_S:
            return limit, False
        return min(limit, max(start + MIN_DISPLAY_S, word_end, spoken_end + _VOCAL_TAIL_PAD_S)), True

    if not words or word_end - start > MAX_DISPLAY_S:
        return None
    last_word = words[-1]
    last_duration = float(_word_end(last_word)) - float(_word_start(last_word))
    if word_end - start >= MIN_DISPLAY_S and last_duration >= _BAD_WORD_MAX_S:
        return None
    duration = min(MAX_DISPLAY_S, max(MIN_DISPLAY_S, 1.2 + _units(text) * 0.35))
    return min(limit, max(word_end, start + duration)), True


def _end_when_speech_ends(drafts, voice=()):
    """按实际人声收窄异常长尾，其余屏沿用 D9 末词收尾及 D14 错时词隔离。"""
    out, vocal_tails = [], set()
    voice_starts = [a for a, _ in voice]
    voice_ends = [b for _, b in voice]
    previous_end = float("-inf")
    for i, (start, end, text, words) in enumerate(drafts):
        next_start = drafts[i + 1][0] if i + 1 < len(drafts) else None
        # 原起点若被前一屏占用，先交回旧重叠修复，不能锁住已经落在前一屏里的末端。
        tail = (_vocal_tail_end(start, end, next_start, text, words, voice_starts, voice_ends)
                if start >= previous_end else None)
        if tail is not None:
            end, trimmed = tail
            # 抢不到一个 ASS 时间格时，仍让短屏合并补救，避免锁出不能落盘的零时长屏。
            if trimmed and round(end / _ASS_QUANTUM) > round(start / _ASS_QUANTUM):
                vocal_tails.add(i)
        elif words:
            k = len(words) - 1
            while k > 0 and _word_time_bad(words, k):
                k -= 1
            last = float(_word_end(words[k]))
            if start < last < end:
                end = last
        out.append((start, end, text, words))
        previous_end = max(previous_end, end, start)
    return out, vocal_tails


def _layout_segments(segments, *, polish_marks):
    """排版只在**词的副本**上做记号（决定 35），原词、原 segment 一个字段都不改（R-2）。

    * 改动 3：润色否掉的句号，排版不认（只删不加）。
    * §15.1：记下「润色文在这里是不是句末」（键 ``_pe``，只在最终排版）。
    * §11：词中间的破折号（``s'more—chocolate``）拆成两个词，时间按字母比例分。
    """
    out = []
    for seg in segments:
        layout_seg = copy.copy(seg)
        words = [dict(w) if isinstance(w, dict) else w for w in (getattr(seg, "words", None) or [])]
        refined = getattr(seg, "text", "") or ""
        if words and all(isinstance(w, dict) for w in words):
            _drop_refiner_removed_periods(words, refined)
            if polish_marks:
                _mark_polish_sentence_ends(words, refined)
            # 无空格原文的 AI 字片段必须对准识别原词，混排破折号不能造一个新时间点。
            if getattr(seg, "ai_cut_ids", None) is None and (getattr(seg, "ai_cut_words", None) is None or not (
                    has_unspaced_script(refined) or HANGUL.search(refined)
                    or any(has_unspaced_script(_w_text(w)) for w in words))):
                words = [piece for w in words for piece in _split_inner_dash(w)]
            if (_ends_sentence(refined) or _EN_SENTENCE_END.search(refined)
                    or _ends_sentence(getattr(seg, "zh", ""))):
                words[-1]["_source_sentence_end"] = True
        layout_seg.words = words
        out.append(layout_seg)
    return out


def _drop_refiner_removed_periods(words, refined_text) -> None:
    """改动 3：原词带句号、一一对应的润色词没有句号 → 排版当它没有句号。润色新加的标点一概不搬。"""
    from backend.core.refined_alignment import align_opcodes

    raw = [_w_text(w) for w in words]
    refined = refined_text.split()
    if raw == refined:
        return
    opcodes = align_opcodes(raw, refined)
    if opcodes is None:
        return
    for tag, i1, i2, j1, j2 in opcodes:
        if tag != "equal" and (i2 - i1) != (j2 - j1):
            continue
        for i, j in zip(range(i1, i2), range(j1, j2)):
            if _EN_PERIOD_END.search(raw[i]) and not re.search(r"[.?!]", refined[j]):
                key = "word" if "word" in words[i] else "text"
                words[i][key] = _EN_TRAILING_PUNCT.sub("", raw[i])


def _polish_is_end(tokens, j) -> bool:
    """润色文第 j 个词是不是句末：词尾 . ? !（不算省略号），且后面没有词或下一个词大写开头。"""
    token = tokens[j]
    if (not _EN_PERIOD_END.search(token)
            or re.search(r"(\.\.\.|…)[\"'”’)\]]*$", token)):
        return False
    if j == len(tokens) - 1:
        return True
    following = re.sub(r"^[\"'“‘(\[]+", "", tokens[j + 1])
    return following[:1].isupper()


def _mark_polish_sentence_ends(words, refined_text) -> None:
    """§15.1：在词副本上记「润色文在这里是不是句末」（键 ``_pe``）；并补改动 3 的
    「块长不等、润色文这一段没有句号」：结巴删句号，改口改破折号。整组对不齐就不记。"""
    from backend.core.refined_alignment import _norm, align_opcodes

    raw = [_w_text(w) for w in words]
    refined = refined_text.split()
    if not raw or not refined:
        return
    opcodes = align_opcodes(raw, refined)
    if opcodes is None:
        return
    marks = [False] * len(raw)
    last = None
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for i, j in zip(range(i1, i2), range(j1, j2)):
                if _polish_is_end(refined, j):
                    marks[i] = True
                    last = (i, j)
        elif tag == "replace":
            if _polish_is_end(refined, j2 - 1):
                marks[i2 - 1] = True
                last = (i2 - 1, j2 - 1)
            if not any(re.search(r"[.?!]", refined[j]) for j in range(j1, j2)):
                for i in range(i1, i2):
                    if (_EN_PERIOD_END.search(raw[i])
                            and not re.search(r"(\.\.\.|…)", raw[i])):
                        key = "word" if "word" in words[i] else "text"
                        base = re.sub(r"[.?!]+([\"'”’)\]]*)$", r"\1", raw[i])
                        restart = any(
                            len(parts := [_norm(x) for x in refined[j].split("—")]) >= 2
                            and parts[0] == _norm(base) and parts[1] and parts[1] != parts[0]
                            for j in range(j1, j2) if "—" in refined[j])
                        words[i][key] = base + "—" if restart else base
        elif tag == "insert":
            if i1 > 0 and _polish_is_end(refined, j2 - 1):
                marks[i1 - 1] = True
                last = (i1 - 1, j2 - 1)
    if last and last[1] == len(refined) - 1 and last[0] != len(raw) - 1:
        marks[last[0]] = False
        marks[-1] = True
    for w, mark in zip(words, marks):
        w["_pe"] = mark


_INNER_DASH = re.compile(r"[A-Za-z0-9'][—–](?=[A-Za-z0-9'])")


def _split_inner_dash(word):
    """§11：词中间的破折号也算英文路标——在破折号处把这个词拆成两个，时间按字母比例分。"""
    text = _w_text(word)
    match = _INNER_DASH.search(text)
    if not match:
        return [word]
    cut = match.start() + 2
    left_text, right_text = text[:cut], text[cut:]

    def letters(part):
        return len(re.sub(r"[^A-Za-z]", "", part))

    start, end = float(_word_start(word)), float(_word_end(word))
    middle = start + (end - start) * letters(left_text) / (letters(text) or 1)
    left, right = dict(word), dict(word)
    for piece, piece_text in ((left, left_text), (right, right_text)):
        for key in ("word", "text"):
            if key in piece:
                piece[key] = piece_text
    left["start"], left["end"] = start, middle
    right["start"], right["end"] = middle, end
    if "_pe" in word:
        left["_pe"] = False
    return [left] + _split_inner_dash(right)


def assert_timeline_valid(entries, *, srt: bool = False, ass: bool = False) -> None:
    """三个写出器共用的结构检查。**只检查，绝不修改任何时间。**

    真正的修复只发生在 build_display_timeline 里。走到写出器还有结构问题，
    说明上游漏了，必须报错，不得掩盖（R-14 / §11.1）。

    取整检查按本次实际输出格式条件化：只出 SRT 就只查 1ms；烧录另生成
    内部 ASS 时再查 10ms。两者取整后时间不保证逐条相同，这是正确行为。
    """
    _check_types_and_bounds(entries)
    _check_at(entries, quantum=None, label="原始")
    if srt:
        _check_at(entries, quantum=_SRT_QUANTUM, label="SRT 取整后")
    if ass:
        _check_at(entries, quantum=_ASS_QUANTUM, label="ASS 取整后")


# ── 内部：内部文字（P469）────────────────────────────────────────

def _internal_zh_texts(segments) -> list[str]:
    """每段用于**判断**的内部文字：中文缺句末标点、英文原文表明这句已说完时，补一个句号。

    句末是逗号、顿号、分号、冒号的，换成句号。满足任意一条就算说完：
      1. 这一段英文以 . ? ! 结尾（后面可以跟引号或括号）；
      2. 下一段英文以大写字母开头，第一个词不是 I / I'm / I've 这一类，
         并且前两个词不都是大写开头（排除人名地名：Kyra Berry、New Zealand）；

    **只在内存里用**：不写回 ``seg.zh``、不写进翻译缓存；渲染时按标点规则去掉或变空格，
    观众看不到，也不计入行长与速度。翻译失败或译文为空的段不处理。
    """
    out = []
    for k, seg in enumerate(segments):
        zh = (getattr(seg, "zh", "") or "").strip()
        if zh and zh != _FAILED_MARKER and not _ends_sentence(zh):
            nxt = segments[k + 1] if k + 1 < len(segments) else None
            if _english_says_sentence_ended(seg, nxt):
                zh = (zh[:-1] if zh[-1] in _SOFT_TAIL else zh) + "。"
        out.append(zh)
    return out


def _english_says_sentence_ended(seg, nxt) -> bool:
    if _EN_SENTENCE_END.search((getattr(seg, "text", "") or "").strip()):
        return True
    if nxt is None:
        return False
    words = _EN_WORD.findall(getattr(nxt, "text", "") or "")
    if not words or not words[0][0].isupper() or re.match(r"I('|$)", words[0]):
        return False
    return not (len(words) >= 2 and words[1][0].isupper())


# ── 内部：一条 segment → 若干草稿条目 ────────────────────────────

def _segment_to_drafts(seg, zh, rep: TimelineReport, *, opens_mid=False):
    start = float(getattr(seg, "start", 0.0))
    end = float(getattr(seg, "end", 0.0))

    # G6：这里原来还读一个 `uncertain` 一路运到 `_decorate` 变成 `[?]`。
    # `[?]` 不再进入用户成品，这条运输线上就没有消费者了，整条撤掉。
    #
    # **注意边界**：撤掉的只是 draft 元组里这个中间字段。
    # `seg.uncertain` 本身必须留着——`question_mark_count` 从它算，
    # 而且它要落盘供中断任务恢复时读回。删到那个字段，用户会失去字幕质量提示，
    # 且老任务恢复后全部静默变成「不存疑」——不报错，不崩溃。

    # 翻译失败与空译文是同一件事，只有一种用户可见文案（④ 人工读 #4）。
    # 旧代码有两个分支、两套文案，其中一个还把另一个的哨兵值打到屏幕上。
    if not zh or zh == _FAILED_MARKER:
        original = (getattr(seg, "text", "") or "").strip()
        # 词表位置留**空列表**，不是缺省——这条路本来就没有可靠的词级时间，
        # 造一个出来就是伪造。空词表进 `_find_safe_cut` 会因 len<2 直接返回 None，
        # 于是整条不拆，这正是想要的。
        out = [(start, end, f"{_UNTRANSLATED_PREFIX}{original}", [])]
    else:
        words = list(getattr(seg, "words", []) or [])
        parts = _split_to_fit(start, end, zh, words, rep,
                              opens_mid=opens_mid, closes_mid=not _ends_sentence(zh))
        out = list(parts)
    return out


def _split_to_fit(start, end, zh, words, rep: TimelineReport, *,
                  opens_mid=False, closes_mid=False):
    """把一条字幕切成若干屏。**一份映射实现，两个触发条件。**

    触发条件一 —— 句末标点：一句话一条字幕本来就更好读。这继承自原来的
    ``word_align_segments()``，是 P099/P390 的现有保护，不看时长也要切。
    触发条件二 —— 超过 16 个汉字或时长上限：自然缝优先，>20 字允许中文词缝。

    两个条件共用同一份「译文切点 → 真实原词边界」的映射与验证：
    左词 end <= 右词 start、两边都有正时长；逗号那一刀还要求两边都能达到 0.84 秒。
    证明不了就整条不拆——**绝不按字符中点或字数比例硬切**（R-11）。

    返回四元组 ``(start, end, text, words)``。G12-B 修法 1：词表必须跟着每一屏走，
    否则 `_merge_still_short` 合出来的长文本就再也找不到合法切点。
    """
    if "\n" in zh:
        zh = _join_breaks(zh)
    out = []
    pieces = _cut(start, end, zh, words, _SENT_END, rep, always=True,
                  opens_mid=opens_mid, closes_mid=closes_mid)
    last = len(pieces) - 1
    for index, (p_start, p_end, p_zh, p_words) in enumerate(pieces):
        out.extend(_cut(p_start, p_end, p_zh, p_words, _COMMA, rep,
                        always=False,
                        opens_mid=opens_mid if index == 0 else False,
                        closes_mid=closes_mid if index == last else False))
    return out


def _needs_split(start, end, zh, *, cap=MAX_DISPLAY_S) -> bool:
    return _han_count(zh) > LINE_MAX_HAN or end - start > cap


def _fits_one_line(text) -> bool:
    return _han_count(text) <= LINE_MAX_HAN


def _cut(start, end, zh, words, pattern, rep: TimelineReport, *, always: bool,
         opens_mid=False, closes_mid=False):
    """句末沿用原对齐链；按需拆分统一用汉字、词锚点与读速挑刀，再递归。"""
    cap = _NARROW_CAP_S if _long_screen_allowed(words, zh) else MAX_DISPLAY_S
    if not always and not _needs_split(start, end, zh, cap=cap):
        return [(start, end, zh, words)]
    if always:
        found = _find_safe_cut(start, end, zh, words, pattern,
            require_min_display=False, keep_whole=(opens_mid, closes_mid), cap=cap)
    else:
        use_seams = _han_count(zh) > 20
        found = _pick_single_line_cut(start, end, zh, words, opens_mid, closes_mid,
                                      word_seams=use_seams, recursive=True)
    if found is None:
        if not always and (end - start > cap or _han_count(zh) > 20):
            if len(words) <= 1:
                rep.single_word_over_max += 1
            elif _segment_cuts(zh)[1] or _SENT_END.search(zh):
                rep.mapping_failed_splits += 1
            else:
                rep.no_safe_boundary_splits += 1
        return [(start, end, zh, words)]
    p, idx, left_end, right_start = found
    left, right = zh[:p].strip(), zh[p:].strip()
    seam_mid = not _ends_sentence(left)
    return (_cut(start, left_end, left, words[:idx], pattern, rep, always=always,
                 opens_mid=opens_mid, closes_mid=seam_mid)
            + _cut(right_start, end, right, words[idx:], pattern, rep, always=always,
                   opens_mid=seam_mid, closes_mid=closes_mid))


def _pick_single_line_cut(start, end, text, words, opens_mid, closes_mid, *,
                          word_seams=False, recursive=False, candidates=None):
    """自然缝优先；必要时词缝兜底。每级枚举真实词锚点及延后，挑较快一边读速最低的一刀。"""
    natural = _segment_cuts(text)[1] if candidates is None else candidates
    levels = [([p for p in natural if not _inside_title(text, p)], False)]
    if word_seams:
        seams = [p for p in sorted(_jieba_bounds(text)) if 0 < p < len(text)
                 and (_is_han(text[p - 1]) or text[p - 1] == "》") and _is_han(text[p])
                 and text[p] not in _NO_BREAK_BEFORE
                 and not _left_ends_with_no_break_word(text[:p])]
        levels.extend([([p for p in seams if not _inside_title(text, p)], True), (seams, True)])
    attempts = [(READING_CPS, positions, prefer_fit) for positions, prefer_fit in levels]
    if word_seams:
        attempts.extend((READING_CPS_RESCUE, positions, prefer_fit) for positions, prefer_fit in levels)
    long_pauses = {idx for idx in range(1, len(words))
                   if float(_word_start(words[idx])) - float(_word_end(words[idx - 1]))
                   >= _LONG_SILENCE_S - 1e-9}
    for speed_limit, positions, prefer_fit in attempts:
        best = None
        for p in positions:
            if _cut_forbidden(text, p):
                continue
            left, right, ok = _cut_pieces(text, p, opens_mid, closes_mid)
            if not ok or any(_units(x) < 5 and not _ends_sentence(x) for x in (left, right)):
                continue
            leaves_wide_piece = max(_han_count(left), _han_count(right)) > LINE_MAX_HAN
            if not recursive and leaves_wide_piece:
                continue
            if len(words) < 2:
                continue
            indices = set()
            for ignore_ws in (False, True):
                indices.update(_anchor_indices(words, _ratio_index(text, p, len(words), ignore_whitespace=ignore_ws)))
            # 候选里已有长静音时，绕到相邻词会把整段静音塞进其中一屏。
            for idx in sorted((indices & long_pauses) or indices):
                cut = _legal_cut(start, end, text, words, p, idx, False, None)
                if cut is None:
                    continue
                speech_end, speech_start = cut[2:]
                long_silence = idx in long_pauses
                for delay in ((0.0,) if long_silence else (0.0, 0.1, 0.2, 0.3)):
                    right_start = speech_start + delay
                    left_end = speech_end if long_silence else right_start
                    durations = (left_end - start, end - right_start)
                    if min(durations) < MIN_DISPLAY_S - 1e-9:
                        continue
                    speeds = (_han_speed(start, left_end, left), _han_speed(right_start, end, right))
                    if max(speeds) > speed_limit + 1e-9:
                        continue
                    if not recursive and max(durations) > MAX_DISPLAY_S + 1e-9:
                        continue
                    # 同级先选句末。靠词缝兜底时优先一次切到 16 字以内。
                    key = (not _ends_sentence(left), prefer_fit and leaves_wide_piece,
                           max(speeds), abs(speeds[0] - speeds[1]),
                           _phrase_head_tier(text, p), delay, p, right_start)
                    if best is None or key < best[0]:
                        best = (key, (p, idx, left_end, right_start))
        if best is not None:
            return best[1]
    return None


def _ai_piece_untouched(start, end, text, spans):
    return any((text == span[2] and abs(start - span[0]) < 0.16) if len(span) > 2
               else span[0] <= start + 1e-9 and end <= span[1] + 1e-9 for span in spans)


def _rebalance_wide_screens(fixed, ai_spans=(), vocal_rows=None):
    """合并后通用平衡重拆；两边都合格才拆，未合并的 ≤18 字 AI 原块免疫。"""
    out = []
    for i, row in enumerate(fixed):
        start, end, text, words = row
        if _han_count(text) <= LINE_MAX_HAN or _ai_piece_untouched(start, end, text, ai_spans):
            out.append(row)
            continue
        if "\n" in text:
            text = _join_breaks(text)
        found = _pick_single_line_cut(start, end, text, words,
                                      _row_opens_mid(fixed, i), _row_closes_mid(row))
        if found is None:
            out.append(row)
            continue
        p, idx, left_end, right_start = found
        right = [right_start, end, text[p:].strip(), words[idx:]]
        if vocal_rows and id(row) in vocal_rows:
            vocal_rows[id(right)] = right
        out.extend([[start, left_end, text[:p].strip(), words[:idx]], right])
    return out


def _ratio_index(zh, zh_pos, n_words, *, ignore_whitespace=False):
    """译文里第 ``zh_pos`` 个字符，按比例落在第几个原词上。**全项目唯一实现。**

    ``ignore_whitespace=True`` 时前缀与全文都改用非空白字符计数——
    两边必须用同一口径，只对一边去空白会让比例更歪。

    为什么需要去空白这一档：`sentence_splitter._build_split_segments` 在 LLM 给的
    断开处插入断点记号 `SPLIT_MARK`（以前是拼接空格），合并短屏还会插连接空格，
    ``words`` 里都没有对应的词。于是 ``len(zh)`` 比真正对应词表的字符数大，比例整体偏移。
    记号也是空白字符，这一档会一并去掉。实测偏一个词就足以让合法切点被
    0.84 秒条件误杀（真实成品第 41 条右侧 0.560s / 第 96 条 0.480s，
    去空白后都是 0.880s）。

    这里**只算索引**，切正文仍然用原文本位置 ``zh[:zh_pos]``——
    正文与英文词内空格一个都不能删。

    调用方保证 ``n_words >= 2``（`_find_safe_cut` 开头 `len(words) < 2` 就返回 None），
    所以这里不再重复检查——夹紧到 ``[1, n_words-1]`` 只在那个前提下有意义。
    """
    total = _ratio_weight(zh, ignore_whitespace)
    prefix = _ratio_weight(zh[:zh_pos], ignore_whitespace)
    if total <= 0:
        return 1
    idx = round(prefix / total * n_words)
    return max(1, min(n_words - 1, idx))


_LATIN_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’.\-]*")


def _ratio_weight(text, ignore_whitespace) -> int:
    """比例换算里"这段译文有多长"：每个连续的英文词/数字（Redbrid、Joe's、2024）算 1 个字符，
    不按字母个数算。译文里的英文名在英文原文里也只是 1 个词；按字母算会把切点推到更靠后的词，
    字幕晚出（T121/T191 晚 2.2 秒、T046 晚 2.9 秒）。没有英文词的译文，结果与逐字符计数相同。"""
    squeezed = _LATIN_WORD.sub("L", text)
    return len("".join(squeezed.split())) if ignore_whitespace else len(squeezed)


def _find_safe_cut(start, end, zh, words, pattern, *, require_min_display=True,
                   keep_whole=None, cap=MAX_DISPLAY_S):
    """把译文切点映射到真实原词边界（G12 第三批 B：换屏对位）。

    * 句号那一刀：先按润色文的句号配（§15.1，只在最终排版）；再 P528 方案 B——个数相等且
      首个合法配对位置差 ≤0.35 才直接用（快速步骤），否则走允许跳过的顺序对齐
      （`_align_sentence_cuts`）；都不行退回按比例。
    * 逗号那一刀：比例位置前后各 5 个英文词里找路标——标点优先、再 ≥0.45 秒停顿，
      都过全部合法性检查；找不到退回附近几个词（改动 1）。不设闸（记录 27）。
    * 合法性检查一条都不放宽；最终排版里「可拆可不拆」的那一刀另加每块条件（§12）。
    """
    check = _legal_cut
    if len(words) < 2 or not zh:
        return None
    candidates = sorted(
        dict.fromkeys(p for p in (_cut_position(zh, m.end()) for m in pattern.finditer(zh))
                      if 0 < p < len(zh)),
        key=lambda p: abs(p - len(zh) / 2),
    )
    if pattern is _SENT_END:
        # P574：原文第一词就是一条完整的零秒句，译文也只有一个句间断点。
        # 紧接长空档时用后词真实起点作为左屏上界，交由人声收尾。
        first = words[0]
        if (not require_min_display and len(candidates) == 1 and _ends_sentence(zh)
                and float(_word_start(first)) == float(_word_end(first)) == start
                and float(_word_start(words[1])) - start >= _LONG_SILENCE_S
                and (_ends_sentence(_w_text(first)) or _EN_PERIOD_END.search(_w_text(first)))):
            found = check(start, end, zh, words, candidates[0], 1, require_min_display,
                          keep_whole, cap, zero_word_sentence=True)
            if found is not None:
                return found
        found = _cut_at_polish_periods(start, end, zh, words, require_min_display,
                                       keep_whole, cap)
        if found is not None:
            return found
        # P528 方案 B 快速步骤：个数相等时，离中点最近的首个合法配对位置差 ≤0.35 才信；
        # 超了不再找别的数量配对，直接转顺序对齐
        ordered = sorted(candidates)
        ends = [j + 1 for j, w in enumerate(words[:-1]) if _EN_PERIOD_END.search(_w_text(w))]
        if len(ends) != len(ordered):
            ends = [j for j in ends if not _is_suspicious_period(_w_text(words[j - 1]), "en")]
        if ordered and len(ends) == len(ordered):
            han_total, n = _polish_han_len(zh) or 1, len(words)
            for zh_pos, idx in sorted(zip(ordered, ends), key=lambda t: abs(t[0] - len(zh) / 2)):
                found = check(start, end, zh, words, zh_pos, idx, require_min_display,
                              keep_whole, cap)
                if found is not None:
                    if abs(_polish_han_len(zh[:zh_pos]) / han_total - idx / n) <= _ALIGN_FAST_GATE:
                        return found
                    break
        for zh_pos, idx in sorted(_align_sentence_cuts(zh, words), key=lambda t: abs(t[0] - len(zh) / 2)):
            found = check(start, end, zh, words, zh_pos, idx, require_min_display,
                          keep_whole, cap)
            if found is not None:
                return found
    if pattern is _COMMA:
        n = len(words)
        for ignore_whitespace in (False, True):
            for zh_pos in candidates:
                base = _ratio_index(zh, zh_pos, n, ignore_whitespace=ignore_whitespace)
                for idx in _anchor_indices(words, base):
                    found = check(start, end, zh, words, zh_pos, idx, require_min_display,
                                  keep_whole, cap)
                    if found is not None:
                        return found
            if len("".join(zh.split())) == len(zh):
                break
        return None
    return _find_safe_cut_by_ratio(start, end, zh, words, pattern,
                                   require_min_display=require_min_display,
                                   keep_whole=keep_whole)


def _anchor_indices(words, base):
    """改动 1：比例位置前后各 5 个词里的候选（英文标点优先、再停顿），然后是附近几个词。"""
    n = len(words)
    window = range(max(1, base - _ANCHOR_SPAN), min(n - 1, base + _ANCHOR_SPAN) + 1)
    punct = sorted((j for j in window if _EN_ANCHOR_PUNCT.search(_w_text(words[j - 1]))),
                   key=lambda j: (abs(j - base), j))
    pause = sorted((j for j in window
                    if float(_word_start(words[j])) - float(_word_end(words[j - 1])) >= _ANCHOR_PAUSE_S),
                   key=lambda j: (abs(j - base), j))
    return list(dict.fromkeys(punct + pause)) + list(_nearby_indices(base, n))


def _cut_at_polish_periods(start, end, zh, words, require_min_display, keep_whole, cap):
    """§15.1：句号那一刀先按润色文的句号配——个数相等、每一对位置占比差 ≤0.25 才用。"""
    if not all("_pe" in w for w in words):
        return None
    zh_cuts = sorted(dict.fromkeys(
        p for p in (_cut_position(zh, m.end()) for m in _SENT_END.finditer(zh))
        if 0 < p < len(zh)))
    en_cuts = [j + 1 for j, w in enumerate(words[:-1]) if w["_pe"]]
    if not zh_cuts or len(en_cuts) != len(zh_cuts):
        return None
    han_total, n = _polish_han_len(zh) or 1, len(words)
    if not all(abs(_polish_han_len(zh[:zp]) / han_total - idx / n) <= _POLISH_PAIR_TOL
               for zp, idx in zip(zh_cuts, en_cuts)):
        return None
    for zh_pos, idx in sorted(zip(zh_cuts, en_cuts), key=lambda t: abs(t[0] - len(zh) / 2)):
        found = _legal_cut(start, end, zh, words, zh_pos, idx, require_min_display,
                                keep_whole, cap)
        if found is not None:
            return found
    return None


def _polish_han_len(text: str) -> int:
    return len(_POLISH_HAN_SKIP.sub("", text))


# ── P528 方案 B：允许跳过的顺序对齐（pipelines/P528-正式方案-会话二-2026-10-23.md §5.2；
#    参数与 P528-证据/重放对比.py 候选 B 一个不改）。边界 = (位置, 是否句末强标点, 位置占比)。
_ALIGN_FAST_GATE = 0.35     # 快速步骤：数量配对的位置差门
_ALIGN_TOL = 0.45           # 位置差超过它不配
_ALIGN_STRONG_BONUS = 1.5   # 句末配句末加分
_ALIGN_LEN_PENALTY = 1.0    # 相邻两段相对长度差的惩罚系数


def _align_en_bounds(words):
    """英文词之间的边界：标点（句末为强、可疑句号降弱、带省略号的不算），无标点但停顿 ≥0.45 秒为弱。"""
    n, out = len(words), []
    for j in range(1, n):
        t = _w_text(words[j - 1])
        if not _EN_ANCHOR_PUNCT.search(t):
            if float(_word_start(words[j])) - float(_word_end(words[j - 1])) >= _ANCHOR_PAUSE_S:
                out.append((j, False, j / n))
        elif not re.search(r"(\.\.\.|…)", t):
            strong = bool(_EN_PERIOD_END.search(t)) and not _is_suspicious_period(t, "en")
            out.append((j, strong, j / n))
    return out


def _align_zh_bounds(zh):
    """中文边界：句末（强）与逗号类（弱，书名号内不算、P533 数字内部不算）；同一位置强优先。"""
    total, bounds = _polish_han_len(zh) or 1, {}
    for m in re.finditer(r"[。！？!?]|" + _COMMA.pattern, zh):
        p = _cut_position(zh, m.end())
        if 0 < p < len(zh) and not _cut_forbidden(zh, p):
            strong = bool(_SENT_END.match(m.group())) or bounds.get(p, (0, False))[1]
            bounds[p] = (p, strong, _polish_han_len(zh[:p]) / total)
    return [bounds[p] for p in sorted(bounds)]


def _align_sentence_cuts(zh, words):
    """顺序对齐中英边界（不交叉、两边都可跳过），返回 [(中文句末切点, 英文词索引), ...]。

    只读输入；评分表是函数内的临时数据。没有正分的对齐返回空，由调用方退回比例。"""
    en, cn = _align_en_bounds(words), _align_zh_bounds(zh)

    def score(e, z):
        d = abs(e[2] - z[2])
        if d > _ALIGN_TOL:
            return None
        s = 1.5 * (1 - d / _ALIGN_TOL)
        if e[1] and z[1]:
            return s + _ALIGN_STRONG_BONUS
        if not e[1] and not z[1]:
            return s + 0.2
        return s - 0.3 if z[1] else s - 0.1

    pairs = sorted((i, j, s) for i in range(len(en)) for j in range(len(cn))
                   if (s := score(en[i], cn[j])) is not None)
    best, back = {}, {}
    for i, j, s in pairs:
        b, bp = s, None
        for i2, j2, _ in pairs:
            if i2 < i and j2 < j and (i2, j2) in best:
                v = best[(i2, j2)] + s - _ALIGN_LEN_PENALTY * abs(
                    (en[i][2] - en[i2][2]) - (cn[j][2] - cn[j2][2]))
                if v > b:
                    b, bp = v, (i2, j2)
        best[(i, j)], back[(i, j)] = b, bp
    if not best:
        return []
    k = max(best, key=best.get)
    if best[k] <= 0:
        return []
    chosen = {}
    while k:
        chosen[k[1]] = k[0]
        k = back[k]
    return [(cn[j][0], en[i][0]) for j, i in sorted(chosen.items()) if cn[j][1]]


def _number_punct_cut(text: str, p: int) -> bool:
    """P533：切点 p 紧跟在数字内部的半角 `:` 或 `,` 后面（10:25、3:2、1,000）——不是句子边界，不许切。

    **全项目唯一一份数字规则。** 所有切点都要过 `_legal_cut`（逗号分支、`_split_time`、
    `_english_cut_at`）；候选与判断另在 `_segment_cuts`、`_every_comma_cut_fragments` 用它。
    全角「：」、带空格的写法、普通列举标点不在保护范围。
    看左右邻字时跳过 `SPLIT_MARK`：AI 断句的记号观众看不到，夹在「10:25」里也仍是一个数字
    （⑦.5 发现，用户 2026-10-23 定一起修）。"""
    def skip(i, step):
        while 0 <= i < len(text) and text[i] == SPLIT_MARK:
            i += step
        return i
    punct = skip(p - 1, -1)
    if not (0 < punct and p < len(text) and text[punct] in ",:"):
        return False
    left, right = skip(punct - 1, -1), skip(p, 1)
    return left >= 0 and right < len(text) and text[left].isdecimal() and text[right].isdecimal()


def _cut_forbidden(text: str, p: int) -> bool:
    """「这里不许下刀」——**全项目唯一一份**，所有产生切点的地方都问它（插入④ 3.1）：
    数字内部的半角 `:` `,`（P533，`_number_punct_cut`）；「——」两个「—」中间（P487：「——」算一个标点，
    只能切在它后面）。"""
    # AI 记号/残留换行不可把数字或「——」伪装成两个独立片段。
    visible = re.sub(r"[\x1f\r\n]", "", text)
    q = len(re.sub(r"[\x1f\r\n]", "", text[:p]))
    if not 0 < q < len(visible):
        return False
    a, b = visible[q - 1], visible[q]
    return (_number_punct_cut(visible, q)
            or (a.isdecimal() and b.isdecimal())
            or (a.isdecimal() and b in ",:" and q + 1 < len(visible) and visible[q + 1].isdecimal())
            or a == b == "—")


# cap 保留给句末对齐链的统一调用接口。
def _legal_cut(start, end, zh, words, zh_pos, idx, require_min_display, keep_whole, cap=None,
               *, zero_word_sentence=False):
    """一刀的合法性检查：`_cut_forbidden` 不许的位置不切（P533 数字内部、P487「——」中间）、不重叠、
    在本屏时间内、逗号那一刀两边各 ≥0.84 秒、``keep_whole`` 不把好屏切坏。
    除 `_cut_forbidden` 那一条外，与按比例那一版的内层检查逐条相同；比例那一版只服务句末标点，碰不到这些位置。"""
    if _cut_forbidden(zh, zh_pos):
        return None
    left_end = float(_word_end(words[idx - 1]))
    right_start = float(_word_start(words[idx]))
    if zero_word_sentence:
        left_end = right_start
    if left_end > right_start or not (start < left_end and right_start < end):
        return None
    if require_min_display and (left_end - start < MIN_DISPLAY_S
                                or end - right_start < MIN_DISPLAY_S):
        return None
    if keep_whole is not None:
        opens_mid, closes_mid = keep_whole
        if _screen_ok(zh, opens_mid, closes_mid):
            left_text = zh[:zh_pos].strip()
            seam_mid = not _ends_sentence(left_text)
            if not (_screen_ok(left_text, opens_mid, seam_mid)
                    and _screen_ok(zh[zh_pos:].strip(), seam_mid, closes_mid)):
                return None
    return zh_pos, idx, left_end, right_start


def _w_text(w) -> str:
    """词的文字：优先 ``word``（排版在词副本上改过的是它）。"""
    if isinstance(w, dict):
        return w.get("word") or w.get("text") or ""
    return getattr(w, "word", None) or getattr(w, "text", "") or ""


def _word_times_trusted(words) -> bool:
    """改动 4 条件①：屏里没有一个词超过 2 秒，也没有两个词之间空 ≥2 秒。"""
    if not words:
        return False
    for w in words:
        if float(_word_end(w)) - float(_word_start(w)) > _TRUST_WORD_MAX_S:
            return False
    for a, b in zip(words, words[1:]):
        if float(_word_start(b)) - float(_word_end(a)) >= _TRUST_GAP_MAX_S:
            return False
    return True


def _every_comma_cut_fragments(zh: str) -> bool:
    """改动 4 条件②：这一屏里每个逗号切下去，都会切出不足 6 字的一段。"""
    cuts = [p for p in (_cut_position(zh, m.end()) for m in _COMMA.finditer(zh))
            if 0 < p < len(zh) and not _cut_forbidden(zh, p)]   # P533/P487：与「能不能切」同一口径
    if not cuts:
        return True

    def units(part):
        return _reading_units(part.replace(SPLIT_MARK, "").strip().rstrip("，,；;、：:…—"))
    return all(min(units(zh[:p]), units(zh[p:])) < _FRAGMENT_UNITS for p in cuts)


def _long_screen_allowed(words, zh) -> bool:
    """改动 4（7 秒窄例外「乙」）：两个条件同时满足才允许超过 7 秒。**两处共用这一个判断。**"""
    return _word_times_trusted(words) and _every_comma_cut_fragments(zh)


def _find_safe_cut_by_ratio(start, end, zh, words, pattern, *, require_min_display=True,
                            keep_whole=None):
    """把译文切点按相对位置映射到真实原词边界，逐个验证合法性。

    保证：不把完整原词从中间切开、不伪造词级时间、每个画面时间结构合法。
    不保证：目标语言标点与源语言音频逐秒对应——用户已明确不要求这一点，
    只要求完整译文位于原句总时间范围内。

    返回 ``(译文切点, 原词切点索引, 左段结束, 右段开始)``；找不到返回 None。
    切点索引用于把 ``words`` 一起切开，否则递归时相对位置映射会算到错误区段。

    **两轮，不是两套。** 第一轮按原口径（含空格）算索引；只有当**全部**候选都失败之后，
    才用非空白口径重试一次（G12-B 修法 2）。合法性检查两轮共用，一条都不放宽。
    重试必须写在这里而不是 `_cut` 里：`_cut` 的计数器只在 ``found is None`` 时才加，
    重试若放在外层，第二轮成功了第一轮已经记下的「未能拆分」也收不回来。

    ``keep_whole=(opens_mid, closes_mid)``：P466。**只禁止「把好屏切坏」，不阻止
    「让坏屏变好」**——绝对否决会连能减轻问题的切法一起挡掉（新西兰 328.738s 实测
    退化成一屏 6 行）。
    """
    if len(words) < 2 or not zh:
        return None

    mid = len(zh) / 2
    candidates = sorted(
        dict.fromkeys(
            p for p in (_cut_position(zh, m.end()) for m in pattern.finditer(zh))
            if 0 < p < len(zh)
        ),
        key=lambda p: abs(p - mid),
    )
    for ignore_whitespace in (False, True):
        for zh_pos in candidates:
            base = _ratio_index(zh, zh_pos, len(words),
                                ignore_whitespace=ignore_whitespace)
            # 比例映射落到的那一对词时间重叠时，原来整条切点作废。真实数据里
            # 零时长词很常见（90 秒样本的 `we're` 就是 start==end），于是
            # 本该切开的句末切不动，一个完整句和一个半句被迫留在同一屏。
            # 正文切点不动，只把时间锚点在邻近词里挪一挪；
            # **每个锚点都把全部条件查完再决定用不用它**。
            for idx in _nearby_indices(base, len(words)):
                left_end = float(_word_end(words[idx - 1]))
                right_start = float(_word_start(words[idx]))
                if left_end > right_start:          # 原词时间重叠，这一刀不安全
                    continue
                if not (start < left_end and right_start < end):
                    continue
                if require_min_display and (
                    left_end - start < MIN_DISPLAY_S or end - right_start < MIN_DISPLAY_S
                ):
                    continue
                if keep_whole is not None:
                    opens_mid, closes_mid = keep_whole
                    if _screen_ok(zh, opens_mid, closes_mid):
                        left_text = zh[:zh_pos].strip()
                        seam_mid = not _ends_sentence(left_text)
                        if not (_screen_ok(left_text, opens_mid, seam_mid)
                                and _screen_ok(zh[zh_pos:].strip(), seam_mid, closes_mid)):
                            continue
                return zh_pos, idx, left_end, right_start
        if len("".join(zh.split())) == len(zh):
            break   # 正文里一个空白都没有，第二轮与第一轮逐位相同，不必空跑
    return None


def _nearby_indices(base, n_words):
    """从比例映射点向两侧交替搜索合法的时间锚点，最多 ``_MAP_SEARCH_SPAN`` 个词。"""
    yield base
    for step in range(1, _MAP_SEARCH_SPAN + 1):
        for idx in (base - step, base + step):
            if 1 <= idx <= n_words - 1:
                yield idx


def _cut_position(zh: str, pos: int) -> int:
    """把切点推到收尾引号/括号之后。

    `_SENT_END` 匹配的是 `。` 本身，`m.end()` 落在句号与右引号之间——
    于是 `”` 被单独切成一屏，再粘到下一句上（10 分钟样本 451–459 秒实见）。
    """
    while pos < len(zh) and zh[pos] in _TRAILING_CLOSERS:
        pos += 1
    return pos


def _ends_sentence(text: str) -> bool:
    """这段文字是不是停在一个完整句子的末尾（收尾引号/括号先剥掉）。"""
    stripped = (text or "").rstrip().rstrip(_TRAILING_CLOSERS).rstrip()
    return bool(stripped) and bool(_SENT_END.fullmatch(stripped[-1]))


def _has_internal_sentence_end(text: str) -> bool:
    """这一屏里面有没有一道「一句话说完了」的缝（屏尾那一处不算）。"""
    body = (text or "").rstrip()
    while body and body[-1] in _TRAILING_CLOSERS:
        body = body[:-1].rstrip()
    if body and _SENT_END.fullmatch(body[-1]):
        body = body[:-1]
    return bool(_SENT_END.search(body))


def _screen_ok(text: str, opens_mid: bool, closes_mid: bool) -> bool:
    """P466 不变量：**一屏要么全是完整句子，要么是同一句话的一段。**

    屏内有句界说明它装了不止一句；此时任何一端还挂着半句，画面上就是
    「完整句 + 半句」（「我现在就吃了吗？ 有点酸，」）。屏内没有句界 = 整屏在同一句里。
    两句完整短句同屏（「好梦。 已经吃下去了。」）合法，长句分屏也合法。
    """
    if _has_internal_sentence_end(text):
        return not (opens_mid or closes_mid)
    return True


def _row_opens_mid(rows, i) -> bool:
    """第 i 屏是不是从一句话的中间开始的 —— **看上一屏的文字，不存字段**。"""
    return i > 0 and not _ends_sentence(rows[i - 1][2])


def _row_closes_mid(row) -> bool:
    """这一屏是不是停在一句话的中间 —— 看它自己的文字。"""
    return not _ends_sentence(row[2])


def _word_start(w):
    return w["start"] if isinstance(w, dict) else getattr(w, "start", 0.0)


def _word_end(w):
    return w["end"] if isinstance(w, dict) else getattr(w, "end", 0.0)


# 插入④ 施工 B D14（P542 显示层）：识别给出的「零长度、又离前一个词 1 秒以上」的词时间标错了
# （新西兰 23:11「Cove.」标在 10 秒后）。算停顿（D11、D13）、算「这一屏话说完」（D9）时绕开它；
# 只隔离，不改识别结果。**全项目只此一份**，拆句也从这里取。
_BAD_WORD_MAX_S = 0.02
_BAD_WORD_GAP_S = 1.0


def _word_time_bad(words, k) -> bool:
    if k <= 0:
        return False
    w = words[k]
    return (float(_word_end(w)) - float(_word_start(w)) < _BAD_WORD_MAX_S
            and float(_word_start(w)) - float(_word_end(words[k - 1])) > _BAD_WORD_GAP_S)


# 插入④ 施工 B R1：AI 每一刀的「刀前词｜刀后词」按刀所在的位置记——位置 = 刀前面有几个「字」
# （去掉空白、断点记号和标点后的字数，与拆句 `_cut_positions` 同一个数法）。按第几刀记会在
# `_cut_positions` 扔掉末尾一刀后全错位。
_CUT_PUNCT = re.compile(r'[，,。．.！!？?、；;：:…—“”‘’"\'（）()《》「」『』【】]')


def _cut_key(text: str) -> int:
    return len(_CUT_PUNCT.sub("", "".join(text.split())))


def _en_tokens(text: str) -> list[str]:
    """兼容旧入口，使用通用词流，仍按原来的英文拆词口径。"""
    return [token for token, _ in source_token_spans(text)]


# ── 内部：时间修复（唯一执行一次的地方）──────────────────────────

def _repair_times(drafts, rep: TimelineReport, ai_spans=(), *, vocal_tails=()):
    """收紧重叠 → 空档补到 0.84 → 合并短屏 → 合并后重拆 → 7 秒封顶
    → 补阅读时间 → 仍偏短的再合并一轮 → 记偏短。

    补救只允许向后延长、只吃真空白（R-7：字幕提前出现完全禁止）；**不推后下一屏**
    （插入④ 施工 B D4，管所有屏：0f 模拟 195 屏被推后出现）。唯一例外是 C19
    （`_nudge_next_for_min`：为凑 0.84 秒最多推后 0.15 秒、不连锁、只救完整一句）。两屏任何时候不重叠。
    """
    fixed = []
    # 值保留行本身，避免重拆替换后旧 id 被重复使用。
    vocal_rows = {}
    prev_end = None
    for i, (start, end, text, words) in enumerate(drafts):
        if prev_end is not None and start < prev_end:
            start = prev_end
        if end < start:
            end = start
        fixed.append([start, end, text, words])
        if i in vocal_tails:
            vocal_rows[id(fixed[-1])] = fixed[-1]
        prev_end = max(prev_end or end, end)

    for i, row in enumerate(fixed):
        if id(row) in vocal_rows:
            continue
        start, end = row[0], row[1]
        limit = fixed[i + 1][0] if i + 1 < len(fixed) else None

        if end - start < MIN_DISPLAY_S:
            want = start + MIN_DISPLAY_S
            end = want if limit is None else min(want, limit)

        row[0], row[1] = start, end

    # 合并必须发生在封顶**之前**：级联合并会把跨度加长，
    # 若先封顶再合并，合出来的条目可以突破 7 秒，A5（每屏最长 7 秒）就守不住了。
    pushed: dict = {}        # C19：被推过的屏（跨两轮合并都记着，不连锁）
    _nudge_next_for_min(fixed, pushed, vocal_rows)
    fixed = _merge_still_short(fixed, vocal_rows)
    fixed = _rebalance_wide_screens(fixed, ai_spans, vocal_rows)

    capped = set()   # ⑦.5 ⑤：30 秒封顶记过账的屏，最后的 7 秒封顶不再重复记
    for i, row in enumerate(fixed):
        if row[1] - row[0] > _NARROW_CAP_S:
            capped.add(id(row))
            # A9：切不动才会走到这里（能切的在 _split_to_fit 已切开）。
            # 封顶后照常交付，但必须记账让用户看见。7 秒封顶在最后（改动 4）。
            rep.capped_no_legal_cut.append(
                (i + 1, round(row[0], 3), round(row[1] - row[0], 3))
            )
            row[1] = row[0] + _NARROW_CAP_S

    # 阅读时间放在拆、合、重拆、封顶全部完成之后，按最终文字算一次——
    # 早算会算错：后面还要合并与重拆，最终一屏的文字已经不是当时那份了。
    _fill_reading_gaps(fixed, vocal_rows)
    # 补完空白仍偏短的再救一次；新合并产物同样经过平衡重拆。
    if any(r[1] - r[0] < MIN_DISPLAY_S - 1e-9 for r in fixed):
        _nudge_next_for_min(fixed, pushed, vocal_rows)
        fixed[:] = _rebalance_wide_screens(_merge_still_short(fixed, vocal_rows), ai_spans, vocal_rows)

    # 原先因读速不够而切不开的长句，补到真实空档后再用源头同一套规则试一次。
    # 只重试 >20 字，不触碰 AI ≤18 字原块，也不再制造另一套切法。
    retried = []
    for i, row in enumerate(fixed):
        a, b, text, words = row
        parts = (_split_to_fit(a, b, text, words, TimelineReport(),
                    opens_mid=_row_opens_mid(fixed, i), closes_mid=not _ends_sentence(text))
                 if _han_count(text) > 20 else [row])
        # 未切开的原行保留身份，30 秒封顶账不会在最后的 7 秒封顶处重复。
        retried.extend([list(part) for part in parts] if len(parts) > 1 else [row])
    fixed = retried

    # 记偏短必须在补救之后：补好的屏不算偏短（P468）。
    shortest = None
    for i, row in enumerate(fixed, 1):
        dur = row[1] - row[0]
        if shortest is None or dur < shortest:
            shortest = dur
        if dur < MIN_DISPLAY_S - 1e-9:
            rep.below_min_display.append((i, round(row[0], 3), round(dur, 3)))
    rep.shortest_s = None if shortest is None else round(shortest, 3)

    # G12 第三批 B（改动 4）：7 秒封顶放在最后；只有「词时间可信 且 每个逗号切下去都碎」的屏不封。
    for i, row in enumerate(fixed, 1):
        if row[1] - row[0] > MAX_DISPLAY_S and not _long_screen_allowed(row[3], row[2]):
            if id(row) not in capped:
                rep.capped_no_legal_cut.append((i, round(row[0], 3), round(row[1] - row[0], 3)))
            row[1] = row[0] + MAX_DISPLAY_S

    return [(r[0], r[1], r[2], r[3]) for r in fixed]


def _reading_units(text: str) -> float:
    """按奈飞口径数字符：全角计 1，拉丁字母/数字/半角标点/空格计 0.5，换行不计。

    「— … “ ” ‘ ’ ·」Unicode 标为宽度不定，中文字幕里按全角计。
    调用方负责先渲染——统计一律按观众看到的文字。
    """
    total = 0.0
    for ch in text:
        if ch == "\n":
            continue
        wide = unicodedata.east_asian_width(ch) in ("W", "F") or ch in _FULL_WIDTH_ZH_PUNCT
        total += 1.0 if wide else 0.5
    return total


def _line_units(text: str) -> float:
    """行长计数，与阅读速度**同一套口径**。"""
    return _reading_units(text)


def _reading_time_s(text: str) -> float:
    """这段文字按每秒 9 单位读完需要多久（未加余量）。"""
    return _reading_units(text) / READING_CPS


def _reading_need_s(row) -> float:
    """这一屏的阅读时间目标：按**最终显示文字**（渲染后、含前缀）计数，
    再加一个 ASS 取整精度（10ms）——写出器分别取整起止时间，最多吃掉 10ms，
    不留这点余量，内存里的每秒 9.00 单位写进文件就成了 9.02。不超过 7 秒。"""
    return min(_reading_time_s(_decorate(row[2])) + _ASS_QUANTUM, _NARROW_CAP_S)


def _fill_reading_gaps(fixed, vocal_rows=()) -> None:
    """只向后吃已有空档补阅读时间：不改下一屏起点，不超过 7 秒。"""
    for i, row in enumerate(fixed):
        if id(row) in vocal_rows:
            continue
        limit = fixed[i + 1][0] if i + 1 < len(fixed) else None
        need = _reading_need_s(row)
        if row[1] - row[0] < need:
            want = row[0] + need
            row[1] = want if limit is None else min(want, limit)


_NUDGE_MAX_S = 0.15      # C19：为凑 0.84 秒，下一屏最多推后这么多（E1 2026-10-28 由 0.1 改：0.72 秒短句要推 0.12）


def _nudge_next_for_min(fixed, pushed: dict, vocal_rows=()) -> None:
    """C19（D4 唯一例外，用户 2026-10-27 看并排视频后定）：差一点点就够 0.84 秒的短屏，
    把紧挨的下一屏往后挪，让它单独成屏，不被并进别人的话（「谢谢」并进「天哪」）。

    识别的词时间按 0.08 秒一格，说 10 格的短句正好 0.80 秒、永远差 0.04 秒。
    六条全满足才推：这一短屏本身是完整一句——自己以句末收尾、前一屏也以句末收尾
    （半截句如 A9「…最好的｜朋友。」照旧并回去；句号可能是 `_internal_zh_texts` 按英文补的）；
    只为凑 0.84（不为阅读时间）；推 ≤0.15 秒；只推下一屏，被推过的屏
    不再推它后面的（``pushed`` 按 id 记、同时存住这一屏本身，免得它被合并释放后 id 被新屏复用；
    两轮合并共用）；推完下一屏仍够读。
    推不了的照旧交给 `_merge_still_short` 并屏。就地改 ``fixed``。"""
    for i in range(len(fixed) - 1):
        row, nxt = fixed[i], fixed[i + 1]
        if (id(row) in vocal_rows or id(nxt) in vocal_rows or id(row) in pushed
                or row[1] - row[0] >= MIN_DISPLAY_S - 1e-9
                or not _ends_sentence(row[2]) or (i and not _ends_sentence(fixed[i - 1][2]))):
            continue
        need = MIN_DISPLAY_S - (nxt[0] - row[0])
        if not 0 < need <= _NUDGE_MAX_S + 1e-9:
            continue
        if nxt[1] - (nxt[0] + need) < max(MIN_DISPLAY_S, _reading_need_s(nxt)) - 1e-9:
            continue
        nxt[0] += need
        row[1] = nxt[0]
        pushed[id(nxt)] = nxt


def _merge_still_short(fixed, vocal_rows=()):
    """补到 0.84 之后仍然偏短的，与相邻条目合并。

    向后延长会被下一条的开始时间挡住——两条字幕背靠背时，前一条延不动。
    真实数据证明这不是边角：英文 26 条、日文 18 条卡在这里，最短仍是 0.080 秒
    （P402 的「哦。」原样）。

    合并规则：不得跨长静音；跨句末的两个半句不拼；优先完整句（P466，见 `_best_merge_window`）；
    不得超过 7 秒。不推迟下一屏来代替合并（插入④ 施工 B D4）。
    仍不足的保留完整文字与有效时间，交给后面的记账。
    """
    changed = True
    while changed:
        changed = False
        for i, row in enumerate(fixed):
            if id(row) in vocal_rows or row[1] - row[0] >= MIN_DISPLAY_S - 1e-9:
                continue
            best = _best_merge_window(fixed, i, vocal_rows)
            if best is None:
                continue
            lo, hi = best
            merged_text = _MERGE_JOINER.join(r[2] for r in fixed[lo:hi + 1])
            merged = [
                fixed[lo][0], max(r[1] for r in fixed[lo:hi + 1]),
                merged_text,
                # 词表按原序拼接。顺序颠倒不会报错——它会让 `left_end > right_start`
                # 恒成立，于是重拆**永远静默失败**：没有异常，只有难看的字幕。
                [w for r in fixed[lo:hi + 1] for w in r[3]],
            ]
            fixed[lo:hi + 1] = [merged]
            changed = True
            break
    return fixed


def _window_is_joinable(fixed, lo, hi, vocal_rows=()) -> bool:
    """窗口内每一道缝都允许合并：不跨长静音，也不回填已收好的静音尾。"""
    if vocal_rows and any(id(row) in vocal_rows for row in fixed[lo:hi + 1]):
        return False
    for k in range(lo, hi):
        if fixed[k + 1][0] - fixed[k][1] >= _LONG_SILENCE_S:
            return False
    return True


def _merge_crosses_sentence_between_fragments(fixed, lo, hi) -> bool:
    """Q19：短屏可并回自己的句子，不能把上一句的尾和下一句的头拼成一屏。"""
    # 句末标在词的副本上。原句组结束时，即使译文缺标点也能认出；同组只认 AI 切出的句末。
    return (_row_opens_mid(fixed, lo) and _row_closes_mid(fixed[hi]) and any(
        words and isinstance(words[-1], dict) and words[-1].get("_source_sentence_end")
        for _, _, _, words in fixed[lo:hi]
    ))


_MERGE_PREFER_HAN = 16    # 常规合并目标
_MERGE_MAX_HAN = 20       # 应急硬上限


def _best_merge_window(fixed, i, vocal_rows=()):
    """常规 ≤16 字；应急相邻合并最多 20 字，仍守 7 秒和长静音边界。"""
    def han_of(lo, hi):
        return _han_count(_MERGE_JOINER.join(r[2] for r in fixed[lo:hi + 1]))

    best = _best_p466_window(fixed, i, vocal_rows)
    if best is not None and han_of(*best) <= _MERGE_PREFER_HAN:
        return best
    candidates = [] if best is None or han_of(*best) > _MERGE_MAX_HAN else [(han_of(*best), 0, best)]
    for lo, hi in ((i - 1, i), (i, i + 1)):
        if (lo < 0 or hi >= len(fixed) or not _window_is_joinable(fixed, lo, hi, vocal_rows)
                or _merge_crosses_sentence_between_fragments(fixed, lo, hi)):
            continue
        span = fixed[hi][1] - fixed[lo][0]
        if han_of(lo, hi) <= _MERGE_MAX_HAN and span <= MAX_DISPLAY_S + 1e-9:
            candidates.append((han_of(lo, hi), span, (lo, hi)))
    return min(candidates)[2] if candidates else None


def _best_p466_window(fixed, i, vocal_rows=()):
    """围住第 ``i`` 条短屏、跨度最小的**合法**窗口。合法 = 缝都可合 +
    合出来的屏满足 P466 不变量 + 不超过 7 秒。

    为什么不能只看左右各一条：真实数据里出现过「一个完整短句被两个半句夹住」——
    欧洲女孩 1663.000s 的「我那时候觉得开口说真的很难。」，左右单独合都会造出
    「完整句 + 半句」，只有把整句连同它的另外半边一起收进同一屏才合法。

    **7 秒上限同时是搜索的剪枝边界**：向外每多收一条跨度只增不减，超过 7 秒立刻停。
    """
    best, best_key = None, None
    lo = i
    while lo >= 0:
        hi = max(i, lo + 1)
        while hi < len(fixed):
            if not _window_is_joinable(fixed, lo, hi, vocal_rows):
                break
            span = max(r[1] for r in fixed[lo:hi + 1]) - fixed[lo][0]
            if span > MAX_DISPLAY_S + 1e-9:
                break                      # 再往右只会更长
            text = _MERGE_JOINER.join(r[2] for r in fixed[lo:hi + 1])
            if (_screen_ok(text, _row_opens_mid(fixed, lo), _row_closes_mid(fixed[hi]))
                    and not _merge_crosses_sentence_between_fragments(fixed, lo, hi)):
                # 优先 ≤16 个汉字，再取跨度最小。
                han = _han_count(text)
                if han > _MERGE_MAX_HAN:
                    break
                key = (han > _MERGE_PREFER_HAN, span)
                if best_key is None or key < best_key:
                    best, best_key = (lo, hi), key
            hi += 1
        if lo < i:
            if not _window_is_joinable(fixed, lo, i, vocal_rows):
                break
            if max(r[1] for r in fixed[lo:i + 1]) - fixed[lo][0] > MAX_DISPLAY_S + 1e-9:
                break                      # 再往左只会更长
        lo -= 1
    return best


# ── 内部：单行标点渲染 ──────────────────────────────────────────

def _decorate(text):
    return _render_line(text)


def _render_line(line: str) -> str:
    """P471 标点渲染（奈飞简中规范）。**全项目唯一实现**，只作用于一行。

    * 中文逗号、句号：行内换成一个半角空格，行首行尾删除，连续空格合成一个；
      紧贴右引号/右括号时删掉它，空格放到收尾符后面（合同增量 #2：新西兰 462.46s）。
    * 半角 `,` `.`：只在紧跟汉字或中文收尾标点时按上一条处理（3.5、Joe's 不动）。
    * 紧跟汉字的半角 `?` `!` 换成全角；问号、叹号、冒号、引号、省略号、破折号保留。
    * 顿号只保留在列举中间，行末的删掉。
    * AI 断句的断点记号 `SPLIT_MARK` 最先删掉，不留任何痕迹（P475）。
    """
    s = _join_breaks(line.replace(SPLIT_MARK, ""))
    s = re.sub(rf"[，。]([{_CLOSER_CLASS}]+)", r"\1 ", s)
    s = re.sub(rf"(?<=[{_HAN}{_ZH_CLOSERS}])[,.](?!\d)", " ", s)
    s = s.replace("，", " ").replace("。", " ")
    s = re.sub(rf"(?<=[{_HAN}])\?", "？", s)
    s = re.sub(rf"(?<=[{_HAN}])!", "！", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"、+$", "", s).strip()


def _is_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "'.-")


def _is_han(ch: str) -> bool:
    return "㐀" <= ch <= "鿿" or "豈" <= ch <= "﫿"


def _inside_title(text: str, k: int) -> bool:
    """位置 k 落在书名号《…》里面。"""
    head = text[:k]
    return head.count("《") > head.count("》")


# ── 内部：结构检查 ──────────────────────────────────────────────

def _check_types_and_bounds(entries):
    """拒绝错误类型，并把「每屏最长 7 秒（带 long_ok 标签的例外屏除外）」在运行时也守住。

    为什么需要这一层：旧的 ``Segment`` 恰好也有 ``.start`` / ``.end`` / ``.text``，
    结构上完全合法——把 Segment 列表直接喂给 ``build_srt()``，它会一声不吭地
    写出一份超过 7 秒的字幕。外审五分钟内就误传了一次。

    **0.84 秒不在这里查**（P468，用户 2026-09-16 确认）：它是补救目标，不是交付门槛。
    补救用尽仍偏短的屏照常交付、记进 ``below_min_display``、界面提示“N 条字幕显示偏短”。
    以前在这里整份报错，一屏 0.5 秒就让用户什么都拿不到。时长为 0 或取整后为 0
    仍由 ``_check_at`` 拦下。
    """
    for i, e in enumerate(entries, 1):
        if not isinstance(e, DisplayEntry):
            raise DisplayTimelineError(
                f"字幕第 {i} 条不是最终显示条目（收到 {type(e).__name__}）——"
                f"写出器只接受 build_display_timeline() 的产物"
            )
        dur = e.end - e.start
        if dur > MAX_DISPLAY_S + 1e-6 and not getattr(e, "long_ok", False):
            raise DisplayTimelineError(
                f"字幕第 {i} 条（{e.start:.3f}s）显示 {dur:.3f}s，"
                f"超过最长 {MAX_DISPLAY_S}s——封顶没跑过"
            )


def _check_at(entries, *, quantum, label):
    prev_end = None
    for i, e in enumerate(entries, 1):
        start = e.start if quantum is None else round(e.start / quantum) * quantum
        end = e.end if quantum is None else round(e.end / quantum) * quantum
        if end <= start:
            raise DisplayTimelineError(
                f"字幕第 {i} 条（{start:.3f}s）{label}显示时长为 0，无法交付"
            )
        if prev_end is not None and start < prev_end:
            raise DisplayTimelineError(
                f"字幕第 {i} 条（{start:.3f}s）{label}与上一条重叠（上一条结束于 {prev_end:.3f}s）"
            )
        prev_end = end
