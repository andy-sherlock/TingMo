"""插入④ 施工 B「切在哪」：P487、P495-4、P529、P532、P534 + 合并规矩统一（C11）。

方案：pipelines/插入4-在哪切-正式方案-2026-10-23.md；合同增量见 pipelines/bug-pipeline-2026-10-23-插入4-施工B.md
（C6″ 用户看片后定「有 AI 记号就先试 AI 那一刀」；C8/C12 删除；C9′ 原话进 debug.log；
C11 合并规矩统一用户看片 1 好 1 差 3 平，2026-10-24 撤掉）。
"""
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.core import display_timeline as dt
from backend.core import sentence_splitter as ss
from backend.translation.base import TranslationResult

DATA = Path(__file__).parent / 'display_data' / '标点对齐'
M = dt.SPLIT_MARK


def _segs(film, n):
    return [SimpleNamespace(**s) for s in
            json.loads((DATA / film / f'第{n}遍' / '显示输入.json').read_text(encoding='utf-8'))]


def _screens(segs):
    return [(round(e.start, 2), round(e.end, 2), e.text) for e in dt.build_display_timeline(segs)]


def _window(screens, t0, t1):
    return [s for s in screens if s[1] > t0 and s[0] < t1]


def _even_words(n, start, end):
    step = (end - start) / n
    return [{"word": f"w{i}", "text": f"w{i}", "start": start + i * step, "end": start + i * step + step * 0.8}
            for i in range(n)]


# ── C2「——」只在后面切（P487） ─────────────────────────────────

def test_cut_inside_double_dash_is_forbidden():
    text = "还有这个小棉花糖夹心——巧克力饼干"
    mid = text.index("——") + 1
    assert dt._cut_forbidden(text, mid)
    assert not dt._cut_forbidden(text, mid + 1)          # 「——」后面可以切


def test_cut_forbidden_keeps_number_rule():
    assert dt._cut_forbidden("起飞时间是10:25。", "起飞时间是10:25。".index(":") + 1)
    assert not dt._cut_forbidden("甲,乙", 2)


def test_legal_cut_refuses_inside_double_dash():
    zh = "还有这个小棉花糖夹心——巧克力饼干我们都很喜欢"
    words = _even_words(12, 0.0, 6.0)
    mid = zh.index("——") + 1
    for idx in range(1, 12):
        assert dt._legal_cut(0.0, 6.0, zh, words, mid, idx, False, None) is None


@pytest.mark.parametrize("n", [1, 2])
def test_newzealand_never_splits_double_dash(n):
    screens = _screens(_segs('新西兰', n))
    bad = [(a, b) for a, b in zip(screens, screens[1:]) if a[2].endswith("—") and b[2].startswith("—")]
    assert bad == []


# ── C4 只数汉字（P529） ─────────────────────────────────────

def test_long_segment_counts_han_only():
    assert ss._han_count is dt._han_count                 # 和显示层同一个数法，不写第二份
    sixteen = SimpleNamespace(zh="对我来说，开始改变的时刻是在大学时。")   # 18 个字符、16 个汉字
    seventeen = SimpleNamespace(zh="对我来说，开始改变的时刻是在大学时候。")
    assert not ss._is_long_zh_segment(sixteen)
    assert ss._is_long_zh_segment(seventeen)


# ── C5 提示词 + C9′ 原话进 debug.log（P532、P534） ────────────────

class _Fake:
    name = "fake"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def translate_raw(self, prompt, max_tokens=8192):
        self.prompts.append(prompt)
        return TranslationResult(translated=[self.reply], backend_name="fake", tokens_used={})


def _seg(zh, text):
    return SimpleNamespace(id=0, start=0.0, end=4.0, zh=zh, text=text, words=[], speaker_change=False)


def test_prompt_gives_english_and_always_cuts(caplog):
    zh = "我觉得有时候最好的旅行决定就是多做你已经热爱的事"
    en = "I think sometimes the best travel decision is just doing more of what you already love."
    reply = "[0.1] 我觉得有时候最好的旅行决定\n[0.2] 就是多做你已经热爱的事"
    fake = _Fake(reply)
    with caplog.at_level(logging.DEBUG, logger=ss.__name__):
        out = ss._llm_batch_split([_seg(zh, en)], [fake], on_wait=lambda *a, **k: None)
    prompt = fake.prompts[0]
    assert en in prompt                                   # AI 看得到英文原话
    assert "需要几刀就给几刀" in prompt and "不算标点" in prompt
    assert "直接跳过" not in prompt                         # 不许「找不到切点就跳过」
    assert reply in caplog.text                           # 原话进日志（任务的 debug.log 收 root 全量 DEBUG）
    assert M in out[0][0].zh


# ── C6′ 记号紧贴逗号：同一刀用同一个数 ───────────────────────────

def test_segment_cuts_puts_cut_after_mark_next_to_comma():
    flat, cuts = dt._segment_cuts(f"对我来说，{M}开始改变的时刻是在大学时。")
    assert cuts == [6]
    assert dt._segment_cuts("对我来说，开始改变")[1] == [5]       # 没有记号的照旧


def test_mark_after_comma_does_not_create_a_four_unit_fragment():
    segs = _segs('新片', 1)
    i = next(k for k, s in enumerate(segs) if s.zh == "对我来说，开始改变的时刻是在大学时。")
    segs[i].zh = f"对我来说，{M}开始改变的时刻是在大学时。"
    texts = [s[2] for s in _window(_screens(segs), segs[i].start, segs[i].end)]
    assert texts == ["对我来说 开始改变的时刻是在大学时"]


# ── C6″ 两处 0a 缓存只带断点记号，时间由 P552 单趟排轴决定 ──

def _with_0a(film, n):
    segs = _segs(film, n)
    zh = json.loads((DATA / film / f'第{n}遍' / '0a拆句.json').read_text(encoding='utf-8'))['zh']
    assert len(zh) == len(segs)
    for s, z in zip(segs, zh):
        s.zh = z
    return segs


LEGACY_MARK_LOCKED = {
    ('新西兰', 1, 267.0, 270.9): [(267.3, 269.7, '可以说 游览新西兰最好的方式'), (269.8, 270.82, '就是自驾游')],
    ('欧洲女孩', 1, 305.5, 311.8): [
        (305.64, 306.76, '所以我觉得'),
        (306.86, 308.36, '只要住在一个'),
        (308.44, 312.20, '必须说英语的地方 再加上读书、看电影'),
    ],
}


@pytest.mark.parametrize("key", list(LEGACY_MARK_LOCKED))
def test_legacy_ai_marks_keep_their_one_line_timeline(key):
    film, n, t0, t1 = key
    assert _window(_screens(_with_0a(film, n)), t0, t1) == LEGACY_MARK_LOCKED[key]


def test_long_screen_tries_legal_word_seams_when_ai_mark_would_create_a_fragment():
    # 没有 AI 词对佐证，末尾「小狗」两字不单独成屏；长块继续试合法词缝。
    text = f"我们今天早上一起骑车在小路上看到了一只可爱{M}小狗"
    words = _even_words(16, 0.0, 6.0)
    out = dt._cut_ladder(0.0, 6.0, text, words, False, False)
    assert out is not None and len(out) == 2
    assert out == dt._cut_ladder(0.0, 6.0, text.replace(M, ""), words, False, False)
    assert all(5 <= dt._han_count(text) <= 16 for _, _, text in out)


# ── C13 需要三屏以上：继续用剩下的 AI 记号切 ──────────────────────

def test_three_screens_all_on_ai_marks():
    a, b, c = "今天早上我们一大早就出发去了湖边", "沿着湖边慢慢走了很久看了很多风景", "最后在小镇上找了一家店吃了午饭"
    text = a + M + b + M + c
    words = _even_words(40, 0.0, 14.0)
    out = dt._cut_ladder(0.0, 14.0, text, words, False, False)
    assert out is not None
    assert [t for _s, _e, t in out] == [a, b, c]


# ── C10 预拆分通道（当前生产不可达）同样受 C6″ 约束 ───────────────────

def test_precomputed_splits_marks_are_used_by_layout():
    seg = SimpleNamespace(id=7, start=0.0, end=6.0, text="x", speaker_change=False, uncertain=False,
                          zh="我觉得有时候最好的旅行决定就是多做你已经热爱的事",
                          words=_even_words(12, 0.0, 6.0))
    out = ss.llm_split_segments([seg], None, pre_splits={7: ["我觉得有时候最好的旅行决定", "就是多做你已经热爱的事"]},
                                on_wait=lambda *a, **k: None)
    assert M in out[0].zh
    texts = [e.text for e in dt.build_display_timeline(out)]
    assert "我觉得有时候最好的旅行决定" in texts


# ── C7 没有 AI 记号时：一行排轴可改变分屏，六份成品的正文与顺序仍保留 ──


@pytest.mark.parametrize("film,n", [(f, n) for f in ('新片', '新西兰', '欧洲女孩') for n in (1, 2)])
def test_no_ai_input_preserves_subtitle_content_and_order(film, n):
    before = json.loads((DATA / '改前答案-86e264b.json').read_text(encoding='utf-8'))['files'][f'{film}{n}']['screens']
    segs = _segs(film, n)
    assert all(M not in s.zh and not getattr(s, 'ai_cut_words', None) for s in segs)
    report = dt.TimelineReport()
    entries = dt.build_display_timeline(segs, report=report)
    assert report.ai_cut_sources == {}
    assert all('\n' not in e.text for e in entries)
    dt.assert_timeline_valid(entries, srt=True, ass=True)

    def content(texts):
        # 断开位置会改变空白及可省略的停顿标点，其余正文和标点依次核对。
        return ''.join(re.sub(r'[，。、]|(?<=[\u3400-\u9fff])[,.](?![0-9])', '', ''.join(text.split()))
                       for text in texts).translate(str.maketrans('!?', '？！'))

    assert content(e.text for e in entries) == content(s['text'] for s in before)


# ── ⑦.5 旧换行先压平，逗号和紧随的 AI 记号仍是同一个断点 ─────────

def test_segment_cuts_treats_mark_after_newline_as_the_same_comma_cut():
    text = f"对我来说，\n{M}开始改变的时刻是在大学时。"
    flat, cuts = dt._segment_cuts(text)
    assert flat == text.replace("\n", "")
    assert cuts == [flat.index(M) + 1]


# ── ⑦.5 #4（Codex + 独立审查员，用户 2026-10-24 定只修这一条）：AI 记号紧跟英文词 / 数字 / 「——」时，
#    梯子也要看得见这一刀（以前切点候选只认「汉字后面的空白」） ─────────────────────────

@pytest.mark.parametrize("left,right", [
    ("我们今天一起看Netflix", "后来大家都觉得这部电影非常精彩"),
    ("他说这个夹心——", "巧克力饼干我们都很喜欢吃的那种"),
    ("那一年是2019", "我第一次去日本旅行看了很多樱花"),
])
def test_ai_mark_after_latin_digit_or_dash_is_seen_by_ladder(left, right):
    text = left + M + right
    words = _even_words(16, 0.0, 6.0)
    out = dt._cut_ladder(0.0, 6.0, text, words, False, False)
    assert out is not None and out[0][2] == left


# ── 合同增量 C9″（⑨ 实测发现）：第三方 nagisa 导入时 basicConfig(level=INFO) 把根日志盖成 INFO，
#    debug.log 从 9 月起收不到任何 DEBUG。必须在全新进程里走真实 `import backend.worker` 才看得见 ──

def test_job_debug_log_receives_debug_after_real_worker_import(tmp_path):
    import subprocess
    import sys
    code = (
        "import logging, sys, pathlib\n"
        "import backend.worker as w\n"
        f"w.LOG_DIR = pathlib.Path({str(tmp_path)!r})\n"
        "u, d = w._setup_file_log('c9')\n"
        "logging.getLogger('backend.core.sentence_splitter').debug('AI 拆句原话（1 条）：探针')\n"
        "print(d)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    debug_log = Path(r.stdout.strip().splitlines()[-1]).read_text(encoding="utf-8")
    assert "[DEBUG] backend.core.sentence_splitter: AI 拆句原话（1 条）：探针" in debug_log
    assert "探针" not in r.stderr                         # 控制台（第三方挂的那个输出）仍只打 INFO
