"""P572 多语言拆句：词对、停顿、提示词和最终排轴，只用本地假模型。"""

import hashlib
import re

import pytest

from backend.core import display_timeline as dt
from backend.core import sentence_splitter as ss
from backend.transcriber_v2 import Segment
from backend.translation.base import TranslationResult


def _words(*items):
    return [dict(word=text, start=start, end=end) for text, start, end in items]


def _segment(text, words, zh=""):
    seg = Segment(id=0, start=words[0]["start"], end=words[-1]["end"], text=text)
    seg.words = words
    seg.zh = zh
    return seg


@pytest.mark.parametrize(("reported", "pair"), [
    ("We don’t ｜ leave", ("don't", "leave")),
    ("It’s a well-known ｜ Ångström", ("known", "ångström")),
    ("déjà ｜ Vu — demain", ("déjà", "vu")),
    ("cafe\u0301 ｜ Voilà", ("café", "voilà")),
    ("문을 닫고 ｜ 먼저 나가요", ("닫고", "먼저")),
    ("駅に着いた ｜ 電話して", ("駅に着いた", "電話して")),
    ("收到消息， ｜ 马上出发。", ("收到消息", "马上出发")),
    ("用Zoom ｜ 开个会", ("用zoom", "开个会")),
    ("ね ｜ ［］", None),
    (" ｜ 出发", None),
    ("確認する", None),
])
def test_word_pair_keeps_original_language(reported, pair):
    assert ss._word_pair(reported) == pair


@pytest.mark.parametrize(("text", "items", "marked"), [
    ("We met.  Then we left.", [("We", 0, 0.3), ("met.", 0.3, 0.9),
                                ("Then", 1.7, 2), ("we", 2, 2.2), ("left.", 2.2, 2.7)],
     "We met. ⏸0.8秒 Then we left."),
    ("문을 닫고 먼저 나가요.", [("문을", 0, 0.3), ("닫고", 0.3, 0.9),
                               ("먼저", 1.7, 2), ("나가요.", 2, 2.7)],
     "문을 닫고 ⏸0.8秒 먼저 나가요."),
    ("문을닫고먼저나가요.", [("문을", 0, 0.3), ("닫고", 0.3, 0.9),
                            ("먼저", 1.7, 2), ("나가요.", 2, 2.7)],
     "문을닫고⏸0.8秒먼저나가요."),
    ("駅に着いたら、電話して。", [("駅に", 0, 0.4), ("着いたら", 0.4, 1.2),
                                   ("電", 2, 2.2), ("話して", 2.2, 2.8)],
     "駅に着いたら、⏸0.8秒電話して。"),
    ("到了车站，马上给我打电话。", [("到", 0, 0.2), ("了车站", 0.2, 1.2),
                                     ("马上", 1.7, 2), ("给我打电话", 2, 3)],
     "到了车站，⏸0.5秒马上给我打电话。"),
    ("Zoomで話して、それから資料を送って。", [("Zoom", 0, 0.4), ("で話して", 0.4, 1.2),
                                               ("それから", 2, 2.3), ("資料を送って", 2.3, 3.2)],
     "Zoomで話して、⏸0.8秒それから資料を送って。"),
    ("到了车站，马上给我打电话。", [("到了车站", 0, 1.2), ("马上", 1.69, 2),
                                     ("给我打电话", 2, 3)],
     "到了车站，马上给我打电话。"),
    ("駅に着いたら、電話して。", [("駅に", 0, 0.4), ("着いたら", 0.4, 1.2),
                                   ("電話して", 4, 4)],
     "駅に着いたら、電話して。"),
])
def test_pause_marks_follow_the_source_word_boundary(text, items, marked):
    assert ss._english_with_pauses(_segment(text, _words(*items))) == marked


def test_pause_in_partially_joined_korean_words_uses_the_character_position():
    words = _words(("그런데", 0.0, 0.3), ("오늘은", 0.3, 0.6), ("바로", 0.6, 1.0),
                   ("가요", 1.8, 2.1), ("아주", 2.1, 2.4), ("좋아요.", 2.4, 3.0))
    seg = _segment("그런데 오늘은 바로가요 아주 좋아요.", words)
    assert ss._english_with_pauses(seg) == "그런데 오늘은 바로⏸0.8秒가요 아주 좋아요."


def test_joined_korean_cut_can_span_multiple_recognized_words():
    words = _words(("지금", 0.0, 0.4), ("공원에", 0.4, 0.7), ("서", 0.7, 1.0),
                   ("전화를", 1.8, 2.2), ("해요", 2.2, 3.0))
    assert dt._ai_cut_word_index(words, "지금공원에서전화를해요.",
                                 ("공원에서", "전화를")) == (3, "原词")


def test_unspaced_source_single_quotes_do_not_break_an_adjacent_pair():
    words = _words(("到了", 0.0, 0.4), ("'车站'", 0.4, 1.5), ("马上", 2.2, 2.6))
    assert dt._ai_cut_word_index(words, "到了'车站'马上", ("车站", "马上")) == (2, "原词")


@pytest.mark.parametrize(("tokens", "refined", "pair", "expected"), [
    (["They", "don’t", "usually—start", "early."], "They don't usually—start early.",
     ("start", "early"), (3, "原词")),
    (["C’était", "déjà", "fini."], "C’était déjà fini.", ("c'était", "déjà"), (1, "原词")),
    (["문을", "닫고", "먼저", "나가요."], "문을 닫고 먼저 나가요.", ("닫고", "먼저"), (2, "原词")),
    (["ここ", "で", "待って", "ください"], "ここで待ってください。", ("ここで", "待って"), (2, "原词")),
    (["ここ", "で", "待っ", "て", "ください"], "ここで待ってください。", ("ここで", "待って"), (2, "原词")),
    (["好", "好听", "讲", "讲", "完"], "好好听讲讲完", ("好听", "讲讲"), (2, "原词")),
    (["走然后来", "然后", "来去"], "走然后来，然后来去", ("然后", "来"), (2, "原词")),
    (["现在", "用", "Zoom", "开个会"], "现在用Zoom开个会", ("用zoom", "开个"), (3, "原词")),
    (["Zoom", "で", "話し", "て", "から"], "Zoomで話してから", ("zoomで", "話して"), (2, "原词")),
    (["早めに", "連らく", "してから", "出発"], "早めに連絡してから出発。", ("早めに", "連絡"), (1, "润色换回")),
    (["我们", "到车战", "就", "联系你"], "我们到车站就联系你。", ("车站", "就联"), (2, "润色换回")),
    (["来て", "すぐ", "来て", "すぐ", "出て"], "来てすぐ、来てすぐ出て", ("来て", "すぐ"), (None, "重复")),
    (["こっちに", "来い", "すぐに", "こっちに", "来い", "すぐに", "動いて"],
     "こっちにきてすぐに、こっちにきてすぐに動いて", ("きて", "すぐに"), (None, "重复")),
    (["駅に", "着いたら電話", "して"], "駅に着いたら電話して。", ("いたら", "電話"), (None, "找不到")),
    (["駅に", "着いたら", "電話", "して"], "駅に着いたら電話して。", ("到了", "给我"), (None, "找不到")),
])
def test_cut_pair_uses_real_recognized_word_boundaries(tokens, refined, pair, expected):
    words = _words(*[(token, i, i + 0.8) for i, token in enumerate(tokens)])
    assert dt._ai_cut_word_index(words, refined, pair) == expected


@pytest.mark.parametrize(("refined", "pair"), [
    ("到了车站马上联系你。", ("车站", "马上")),
    ("到了车站赶快联系你。", ("车站", "赶快")),
])
def test_bad_word_time_is_not_a_cut_candidate(refined, pair):
    words = _words(("到了车站", 0.0, 1.2), ("马上", 4.0, 4.0), ("联系你", 4.0, 4.8))
    assert dt._ai_cut_word_index(words, refined, pair) == (None, "找不到")


def test_mixed_script_ai_cut_does_not_use_synthetic_dash_time():
    left, right = "车站的无线网络信号太差", "所以我们连不上服务器"
    words = _words(
        ("駅の", 0.0, 0.7), ("Wi—Fi", 0.7, 2.0),
        ("が弱くて", 2.0, 3.0), ("接続できない", 3.0, 4.3),
    )
    seg = _segment("駅のWi—Fiが弱くて接続できない。", words, f"{left}{dt.SPLIT_MARK}{right}")
    seg.ai_cut_words = {len(left): ("wi", "fi")}
    assert _timeline([seg], {"找不到": 1, "程序猜": 1}) == [
        (0.0, 2.0, left), (2.0, 4.3, right)
    ]


class _FakeBackend:
    name = "local_stub"

    def __init__(self, *answers):
        self.answers = iter(answers)
        self.prompts = []

    def translate_raw(self, prompt, max_tokens):
        self.prompts.append(prompt)
        return TranslationResult(translated=[next(self.answers)], backend_name=self.name)


def _split(seg, backend):
    def unexpected_wait(*_):
        pytest.fail("本地假模型不应进入重试等待")

    return ss.llm_split_segments([seg], backend, on_wait=unexpected_wait)


def _timeline(split, expected_sources):
    report = dt.TimelineReport()
    rows = dt.build_display_timeline(split, report=report)
    dt.assert_timeline_valid(rows, srt=True, ass=True)
    assert report.ai_cut_sources == expected_sources
    return [(row.start, row.end, row.text) for row in rows]


@pytest.fixture
def english_example():
    source = "We discussed it at length, then emailed the venue about the change."
    left, right = "我们花了很长时间讨论这件事", "然后给会场发邮件说明变更"
    words = _words(
        ("We", 0.0, 0.2), ("discussed", 0.2, 0.8), ("it", 0.8, 1.0),
        ("at", 1.0, 1.2), ("length,", 1.2, 1.8), ("then", 3.0, 3.2),
        ("emailed", 3.2, 3.6), ("the", 3.6, 3.7), ("venue", 3.7, 4.1),
        ("about", 4.1, 4.3), ("the", 4.3, 4.4), ("change.", 4.4, 4.9),
    )
    return _segment(source, words, f"{left}，{right}。"), left, right


def test_english_prompt_and_display_match_pre_p572_output(english_example):
    seg, left, right = english_example
    backend = _FakeBackend(f"[0.1] {left} ‖ length ｜ then\n[0.2] {right}")
    split = _split(seg, backend)
    assert len(backend.prompts) == 1
    prompt = backend.prompts[0]
    assert "英文：We discussed it at length, ⏸1.2秒 then emailed" in prompt
    # UTF-8 全文摘要采自改前 deb96e3 的实际批次提示词，标点、空格和换行也必须一致。
    assert hashlib.sha256(prompt.encode()).hexdigest() == (
        "a1fe4768d127f2f02026ae6f3e7996086b0cfe5e3830db0ab108ba40023b71d3"
    )
    assert _timeline(split, {"原词": 1}) == [(0.0, 1.8, left), (3.0, 4.9, right)]


@pytest.mark.parametrize(("has_cut", "has_fill", "digest"), [
    (True, True, "89ad73787f413428f3b45f0e22aa4c2b335d179e7d995795211c68b3f21802d1"),
    (True, False, "a47ab595264efd1e982775036ab814302371c1dc443e381f385193b0bcf08c31"),
    (False, True, "967bf66287bbdcdd9ca431b6c5a852f9bb8734dfbf5781902afa7a5ebb4fae5c"),
])
def test_english_reask_prompt_matches_pre_p572_output(english_example, has_cut, has_fill, digest):
    seg, left, right = english_example
    source = ss._english_with_pauses(seg)
    prompt = ss._reask_prompt(
        [(seg, 0, seg.zh, source)] if has_cut else [],
        [(seg, len(left), left, right, source)] if has_fill else [],
    )
    assert "英文：We discussed it at length, ⏸1.2秒 then emailed" in prompt
    # 双部分沿用 P572 基线，两种单部分指纹取自本轮施工前的实际提示词。
    assert hashlib.sha256(prompt.encode()).hexdigest() == digest


@pytest.mark.parametrize(("language", "left", "right"), [
    ("日文", "駅に着いたら", "電話して"),
    ("中文", "到了车站", "打电话"),
    ("韩文", "역에도착하면", "전화해"),
])
def test_numbered_guidance_in_first_cut_and_fill_prompts(language, left, right):
    seg = _segment(left + right, _words((left, 0, 1), (right, 1, 2)), "到了车站，打电话。")
    backend = _FakeBackend("[0.1] 到了车站，打电话。")
    ss._llm_batch_split([seg], backend, on_wait=None)
    first, = backend.prompts
    source, _ = ss._prompt_source(seg, language, numbered=True)
    cuts = [(seg, 0, seg.zh, source)]
    fills = [(seg, 4, "到了车站，", "打电话。", source)]
    cut = ss._reask_prompt(cuts, [])
    fill = ss._reask_prompt([], fills)
    both = ss._reask_prompt(cuts, fills)

    assert first.index("先分中文") < first.index("再选编号")
    for term in ("16", "短语边界", "来得及读", "长停顿", "一字不改", "明白了。", "同样的人类。"):
        assert term in first
    for prompt in (first, cut, fill, both):
        assert f"{language}：" in prompt
        for term in ("右屏", "左屏", "核心动作", "条件", "否定", "递增", "0.8", "开口"):
            assert term in prompt
        for obsolete in ("邪魔", "一体在逃", "尽量", "只留 1 段时写", "原样返回 1 段"):
            assert obsolete not in prompt
    for prompt in (first, cut):
        assert "只省 ‖ 编号，保留中文切分" in prompt
        for term in ("每组第 1 段不写 ‖", "本段真实开口", "末段也要写",
                     "[原编号.子编号] 原译文", "第 2 段起加 ‖ 切点编号"):
            assert term in prompt
    example = ["[0.1] 明天如果下雨，", "[0.2] 我们就在家看电影。 ‖ 5"]
    assert first.count("格式示例：") == 1
    assert "格式示例：\n" + "\n".join(example) in first
    assert re.findall(r"^\[\d+\.\d+\].*$", first, re.MULTILINE) == example
    for prompt in (cut, fill, both):
        assert "示例" not in prompt and not re.search(r"\[\d+\.\d+\]", prompt)
    assert "下面有两部分" in both
    assert "下面有两部分" not in cut and "下面有两部分" not in fill
    for term in ("必须拆成至少 2 段", "只拆所列中文", "仅供定位", "只输出", "解释", "注释", "修正"):
        assert term in cut
    for prompt in (fill, both):
        assert "以下各条保持原切分，不要重拆。为「‖」右侧中文只报真实开口编号，不写注释。" in prompt


def test_numbered_source_shows_short_tail_but_filters_early_and_bad_word_times():
    seg = _segment("駅に着いたら電話して", _words(
        ("駅", 0, 0.2), ("に", 0.2, 0.45), ("着いたら", 1.8, 1.8), ("電話して", 2, 2.3),
    ))
    source, visible = ss._prompt_source(seg, "日文", numbered=True)
    assert visible == {3}
    assert "【3】電話して" in source and "3=2.00" in source


def test_worker_keeps_english_prompts_when_names_contain_accents(monkeypatch, tmp_path):
    from backend import worker
    from backend.translation import orchestrator

    left, right = "我跟乔塞和莉娅谈了很久", "不过我们暂时还没收到答复"
    source = "I spoke to José and Léa, but we haven't heard back yet."
    tokens = source.split()
    words = _words(*[(token, i * 0.3, i * 0.3 + 0.3) for i, token in enumerate(tokens)])
    seg = _segment(source, words, f"{left}，{right}。")
    backend = _FakeBackend(f"[0.1] {left}\n[0.2] {right}", "[补0] Léa ｜ but")
    monkeypatch.setattr(orchestrator, "_build_llm_backends", lambda _: [backend])

    srt = tmp_path / "subtitles.srt"
    report = worker._step_subtitle([seg], [{}], {}, srt, tmp_path / "unused.ass",
                                   False, "yes", None, 1920, 1080, "en")

    assert len(backend.prompts) == 2
    assert all(f"英文：{source}" in prompt for prompt in backend.prompts)
    assert report.ai_cut_sources == {"原词": 1}
    assert right in srt.read_text(encoding="utf-8")


def test_japanese_split_and_reask_keep_both_real_boundaries():
    source = "現場で状況を確認したら、駅前にいる仲間へ無線で知らせて、それから全員で建物の外に出てください。"
    left = "先留在现场把目前的情况查清楚"
    middle = "然后用无线电通知车站前的同伴"
    right = "最后所有人一起离开这栋大楼"
    words = _words(
        ("現場で", 0.0, 0.6), ("状況を", 0.6, 1.15), ("確認した", 1.15, 1.9), ("ら、", 1.9, 2.15),
        ("駅前", 3.35, 3.75), ("にいる", 3.75, 4.05), ("仲間へ", 4.05, 4.4),
        ("無線で", 4.4, 4.65), ("知らせて、", 4.65, 5.35),
        ("それ", 6.55, 6.8), ("から", 6.8, 7.0), ("全員で", 7.0, 7.45),
        ("建物の外に", 7.45, 8.1), ("出てください。", 8.1, 9.0),
    )
    seg = _segment(source, words, f"{left}，{middle}，{right}。")
    backend = _FakeBackend(
        f"[0.1] {left}，{middle}\n[0.2] {right}",
        f"[0.1] {left}\n[0.2] {middle} ‖ 4\n[补0] 9",
    )

    split = _split(seg, backend)
    assert len(backend.prompts) == 2
    first, reask = backend.prompts
    for prompt in (first, reask):
        assert "日文：" in prompt
        assert "⏸1.2秒【4】駅前" in prompt and "⏸1.2秒【9】それ" in prompt
        assert "刀前词 ｜ 刀后词" not in prompt
        assert all(term in prompt for term in ("核心动作", "条件", "否定", "0.8", "编号"))
    assert "超过18个汉字" in reask
    assert f"[补0] {left}，{middle}， ‖ {right}。" in reask
    assert split[0].zh.replace(dt.SPLIT_MARK, "") == seg.zh
    assert split[0].words == words
    assert split[0].ai_cut_ids == {len(left): 4, len(left) + len(middle): 9}
    assert _timeline(split, {"原词编号": 2}) == [
        (0.0, 2.15, left), (3.35, 5.35, middle), (6.55, 9.0, right)
    ]


def test_japanese_fill_only_reask_explains_which_chinese_ending_to_match():
    seg = _segment("浜辺に着いた。天気がよかった。昼食を食べた。", _words(("浜辺に", 0, 5)))
    prompt = ss._reask_prompt([], [
        (seg, 0, "我们到了海边。天气很好。", "接着去吃午饭。", seg.text),
    ])
    assert "编号" in prompt and "刀前词" not in prompt
    assert "核心动作" in prompt


@pytest.mark.parametrize("first_suffix", ["", " ‖ 2"])
def test_japanese_cut_uses_right_opening_and_ignores_first_line_hint(first_suffix):
    left = "我们先到了海边。天气特别好。"
    right = "接着大家一起去吃了午饭。"
    source = "先に海辺に着いた。天気がよかった。それからみんなで昼食を食べた。"
    words = _words(("先に海辺に", 0, 0.8), ("着いた。", 0.8, 1.6), ("天気が", 1.6, 2.0),
                   ("よかった。", 2.0, 3.0), ("それから", 3.0, 3.5),
                   ("みんなで昼食を", 3.5, 4.1), ("食べた。", 4.1, 5.0))
    seg = _segment(source, words, left + right)
    split, = _split(seg, _FakeBackend(
        f"[0.1] {left}{first_suffix}\n[0.2] {right} ‖ 4",
    ))
    assert split.zh == left + dt.SPLIT_MARK + right
    assert split.ai_cut_ids == {dt._cut_key(left): 4}
    assert split.ai_cut_words is None


def test_seg_minus_868_uses_the_word_after_the_aligned_left_side():
    words = _words(
        ("そう", 580.124375, 580.284375), ("だ", 580.284375, 580.444375),
        ("よ。", 580.444375, 580.524375), ("お", 581.404375, 581.484375),
        ("さだ", 581.484375, 581.724375), ("さん", 581.724375, 581.964375),
        ("なら", 581.964375, 582.124375), ("きっと", 582.684375, 583.004375),
        ("どんな", 583.084375, 583.404375), ("夢", 583.404375, 583.564375),
        ("だ", 583.564375, 583.724375), ("って", 583.724375, 583.804375),
        ("叶う", 583.884375, 584.124375), ("よ。", 584.124375, 584.284375),
    )
    seg = _segment("そうだよ。尾崎さんならきっとどんな夢だって叶うよ。", words,
                   dt.SPLIT_MARK.join(("是啊。", "尾崎先生的话，", "什么梦想都一定能实现。")))
    seg.id = -868
    seg.ai_cut_words = {2: ("そうだよ", "尾崎さん"), 8: ("尾崎さんなら", "きっと")}
    report = dt.TimelineReport()
    rows = dt.build_display_timeline([seg], report=report)

    dt.assert_timeline_valid(rows, srt=True, ass=True)
    assert report.ai_cut_sources == {"润色换回": 2}
    assert [r.start for r in rows] == pytest.approx([580.124375, 581.404375, 582.684375])


@pytest.mark.parametrize(("raw", "refined", "right", "start", "end"), [
    (("おさだ", "さんなら駅に行こう"), "そうだよ尾崎さんなら駅に行こう", "尾崎さん", 3.0, 3.0),
    (("さんなら駅に行こう",), "そうだよ尾崎さんなら駅に行こう", "尾崎さん", 1.7, 2.2),
    (("よおさだ", "さんなら駅に行こう"), "そうだよ尾崎さんなら駅に行こう", "尾崎さん", 1.7, 2.2),
    ((), "そうだよ尾崎さん", "尾崎さん", 1.7, 2.2),
])
def test_left_anchor_refuses_bad_times_insertions_interior_cuts_and_missing_next_word(raw, refined, right, start, end):
    words = _words(("そうだ", 0, 0.6), ("よ", 0.6, 1.0))
    if raw and raw[0].startswith("よ"):
        del words[-1]  # 刀前末字和刀后音节落在同一个原词里。
    words += _words(*[(token, start + i, end + i) for i, token in enumerate(raw)])
    assert dt._ai_cut_word_index(words, refined, ("そうだよ", right)) == (None, "找不到")


@pytest.mark.parametrize(("translated_stop", "same_group"), [
    ("。", False), ("", False), ("。", True),
], ids=["translated-stop", "source-stop", "same-group-with-ai-cut"])
def test_q19_seg_minus_134_does_not_join_tail_to_next_sentence_head(translated_stop, same_group):
    first = _segment("今ベルトを持ってるのは俺たち三人だけだ。", _words(
        ("イカ、", 205.76, 206.32), ("今", 207.36, 207.52), ("ベルト", 207.52, 207.92),
        ("を", 207.92, 207.92), ("持っ", 207.92, 208.08), ("てる", 208.08, 208.32),
        ("の", 208.32, 208.4), ("俺", 208.4, 208.48), ("たち", 208.48, 208.64),
        ("三", 208.64, 208.88), ("人", 208.88, 208.96), ("だけ", 208.96, 209.12),
        ("だ。", 209.12, 210.24),
    ), f"现在拿着腰带的{dt.SPLIT_MARK}只有我们三个人{translated_stop}")
    first.id = -134
    first.ai_cut_words = {7: ("今ベルトを", "持ってるのは")}
    follow = _segment("ベルトを持っている以上、俺たちはオルフェノクを倒さなければならない。", _words(
        ("ベルト", 211.04, 211.28), ("を", 211.28, 211.36), ("持っ", 211.36, 211.44),
        ("てる", 211.44, 211.68), ("じゃ、", 211.68, 211.84), ("俺", 212.8, 212.96),
        ("たち", 212.96, 213.2), ("オルフェノコ", 213.2, 213.76), ("を", 213.76, 213.76),
        ("倒さ", 213.76, 214.08), ("なけれ", 214.08, 214.4), ("ば", 214.4, 214.4),
        ("なら", 214.4, 214.56), ("ない。", 214.56, 214.8),
    ), f"既然拿着腰带，{dt.SPLIT_MARK}我们就必须打倒奥尔菲诺。")
    follow.id = -147
    follow.ai_cut_words = {6: ("ベルトを", "持っている以上")}
    segments = [first, follow]
    if same_group:
        together = _segment(first.text + follow.text, first.words + follow.words,
                            first.zh + dt.SPLIT_MARK + follow.zh)
        boundary = dt._cut_key(first.zh)
        together.ai_cut_words = {**first.ai_cut_words, boundary: ("人だけだ", "ベルトを"),
                                 boundary + 6: follow.ai_cut_words[6]}
        segments = [together]
    report = dt.TimelineReport()
    rows = dt.build_display_timeline(segments, report=report)

    dt.assert_timeline_valid(rows, srt=True, ass=True)
    assert report.ai_cut_sources == ({"润色换回": 2, "原词": 1} if same_group else {"润色换回": 2})
    assert rows[1].text == "只有我们三个人"
    assert rows[1].end <= follow.start and rows[2].start == follow.start
    next_sentence = "".join(r.text for r in rows[2:]).replace(" ", "")
    assert next_sentence == "既然拿着腰带我们就必须打倒奥尔菲诺"
    assert all("_source_sentence_end" not in word for word in first.words + follow.words)


def test_chinese_source_text_can_split_without_changing_its_words():
    left = "今天早晨我在车站等了半个小时"
    right = "最后还是决定坐公交车去公司"
    source = f"{left}，{right}。"
    words = _words(
        ("今天早晨", 0.0, 0.5), ("我在车站", 0.5, 1.2), ("等了半个", 1.2, 1.9),
        ("小时，", 1.9, 2.3), ("最后还是", 3.1, 3.9),
        ("决定坐公交车", 3.9, 4.5), ("去公司。", 4.5, 5.2),
    )
    seg = _segment(source, words, source)
    backend = _FakeBackend(f"[0.1] {left}\n[0.2] {right} ‖ 4")

    split = _split(seg, backend)
    assert len(backend.prompts) == 1
    assert "⏸0.8秒【4】最后还是" in backend.prompts[0]
    assert "刀前词 ｜ 刀后词" not in backend.prompts[0]
    assert "16 个汉字以内为目标" in backend.prompts[0]
    assert split[0].zh.replace(dt.SPLIT_MARK, "") == source
    assert split[0].ai_cut_ids == {len(left): 4}
    assert _timeline(split, {"原词编号": 1}) == [(0.0, 2.3, left), (3.1, 5.2, right)]


def test_chinese_fill_only_reask_explains_how_to_report_the_cut():
    left, right = "我到车站后", "马上给你打电话"
    source = f"{left}⏸0.8秒{right}"
    seg = _segment(left + right, _words((left, 0.0, 1.0), (right, 1.8, 3.0)))
    prompt = ss._reask_prompt([], [(seg, len(left), left, right, source)])
    assert f"中文：{source}" in prompt
    assert f"[补0] {left} ‖ {right}" in prompt
    assert "编号" in prompt and "刀前词" not in prompt


@pytest.mark.parametrize(("language", "source", "items", "pair"), [
    ("韩文", "문을 닫고 먼저 나가요.", [
        ("문을", 0, 0.3), ("닫고", 0.3, 0.9), ("먼저", 2.1, 2.4), ("나가요.", 2.4, 3.5),
    ], "닫고 ｜ 먼저"),
    ("外语", "On ferme la fenêtre, puis on descend à pied.", [
        ("On", 0, 0.2), ("ferme", 0.2, 0.4), ("la", 0.4, 0.5), ("fenêtre,", 0.5, 0.9),
        ("puis", 2.1, 2.4), ("on", 2.4, 2.5), ("descend", 2.5, 3), ("à", 3, 3.1), ("pied.", 3.1, 3.5),
    ], "fenêtre ｜ puis"),
])
def test_spaced_languages_use_word_rules_with_a_source_label(language, source, items, pair):
    left, right = "先把这边关好", "然后下去看看"
    seg = _segment(source, _words(*items), f"{left}，{right}。")
    backend = _FakeBackend(f"[0.1] {left} ‖ {pair}\n[0.2] {right}")
    split = _split(seg, backend)
    assert len(backend.prompts) == 1
    assert f"{language}：{ss._english_with_pauses(seg)}" in backend.prompts[0]
    assert "紧挨在刀前词后面的那一个词" in backend.prompts[0]
    assert _timeline(split, {"原词": 1}) == [(0, 0.9, left), (2.1, 3.5, right)]


def test_unknown_id_can_be_corrected_in_one_numbered_reask():
    left, right = "请把今天收到的资料放在桌上", "开完会以后我再一起整理"
    source = f"{left}，{right}。"
    words = _words((f"{left}，", 0.0, 2.0), (f"{right}。", 2.0, 4.1))
    seg = _segment(source, words, source)
    backend = _FakeBackend(f"[0.1] {left}\n[0.2] {right} ‖ 99", "[补0] 1")
    split = _split(seg, backend)
    assert len(backend.prompts) == 2
    assert _timeline(split, {"原词编号": 1}) == [
        (0.0, 2.0, left), (2.0, 4.1, right)
    ]


def test_bad_word_time_does_not_return_as_a_guessed_cut():
    left, right = "请把资料带到车站", "马上和我会合"
    words = _words(("资料を駅まで", 0.0, 1.25), ("すぐ来て", 4.0, 4.0))
    seg = _segment("資料を駅まですぐ来て", words, f"{left}{dt.SPLIT_MARK}{right}")
    seg.ai_cut_words = {len(left): ("駅まで", "すぐ")}
    report = dt.TimelineReport()
    assert dt._ai_sentence_drafts(seg, seg.zh, report) is None
    assert report.ai_cut_sources == {"找不到": 1, "整句退回": 1}


def test_bad_trailing_no_space_word_time_does_not_keep_screen_up():
    seg = _segment("駅で会いましょうね。", _words(
        ("駅で", 0.0, 0.6), ("会いましょう", 0.6, 2.1), ("ね。", 12.0, 12.0),
    ), zh="我们在车站见面吧")
    assert ss._english_with_pauses(seg) == seg.text
    assert _timeline([seg], {}) == [(0.0, 2.1, seg.zh)]

def test_p586_accepted_lyrics_can_occupy_their_own_screen():
    seg = _segment("広がる宇宙、Can you feel 小さな星の話をしよう。",
                   _words(("広がる宇宙", 0, 1.2), ("Can you feel", 1.2, 2.7),
                          ("小さな星の話をしよう", 2.7, 4.7)),
                   "在广阔的宇宙中，Can you feel，来聊聊小小星球的故事吧。")
    result, = _split(seg, _FakeBackend(
        "[0.1] 在广阔的宇宙中\n[0.2] Can you feel ‖ 1\n[0.3] 来聊聊小小星球的故事吧 ‖ 2"))
    assert result.zh.split(dt.SPLIT_MARK) == [
        "在广阔的宇宙中，", "Can you feel，", "来聊聊小小星球的故事吧。"]
    assert result.zh.replace(dt.SPLIT_MARK, "") == seg.zh
    assert result.ai_cut_ids == {
        dt._cut_key("在广阔的宇宙中"): 1,
        dt._cut_key("在广阔的宇宙中，Can you feel"): 2,
    }


@pytest.mark.parametrize("answer,kept", [("[0.1] 明白了。", True),
                                         ("[0.1] 明白了。 ‖ 2", True),
                                         ("[0.1] 懂了。", False), ("[0.2] 明白了。", False)])
def test_p587_single_answer_preserves_only_original_sentence(answer, kept, caplog):
    seg = _segment("わかりました。", _words(("わかりまし", 0, 1.0), ("た", 2.84, 3.5)), "明白了。")
    backend = _FakeBackend(answer)
    with caplog.at_level("INFO", logger=ss.__name__):
        result, = _split(seg, backend)
    assert result is seg and len(backend.prompts) == 1
    assert result.zh == "明白了。" and not getattr(result, "ai_cut_ids", None)
    assert "同样的人类" in backend.prompts[0] and "明白了" in backend.prompts[0]
    assert f"正常保留 {int(kept)} 条" in caplog.text
    assert f"未采用 {int(not kept)} 条" in caplog.text


def test_unspaced_korean_uses_ids_and_spaced_korean_keeps_pairs_in_same_film():
    left, right = "我们离开车站以后", "就立即给在等消息的大家打电话"
    items = _words(("역에", 0, 0.8), ("도착하면", 0.8, 2), ("전화해", 2, 2.6), ("주세요", 2.6, 4))
    first = _segment("역에도착하면전화해주세요", items, left + "，" + right)
    second = _segment("역에 도착하면 전화해 주세요", items, first.zh)

    class KoreanBackend(_FakeBackend):
        def translate_raw(self, prompt, max_tokens):
            self.prompts.append(prompt)
            if "【2】" in prompt:
                answer = f"[0.1] {left}\n[0.2] {right} ‖ 2"
            else:
                answer = f"[0.1] {left} ‖ 도착하면 ｜ 전화해\n[0.2] {right}"
            return TranslationResult(translated=[answer], backend_name=self.name)

    backend = KoreanBackend()
    numbered, spaced = ss.llm_split_segments([first, second], backend, source_language="ko",
                                              on_wait=lambda *_: pytest.fail("unexpected retry"))
    assert len(backend.prompts) == 2
    assert numbered.ai_cut_ids == {len(left): 2}
    assert spaced.ai_cut_words == {len(left): ("도착하면", "전화해")}


def test_spaced_korean_with_corrected_words_still_uses_pair_prompt():
    seg = _segment("문을 닫고 먼저 나가요.", _words(("문", 0, 0.8), ("닫아", 0.8, 1.8),
                                                ("먼", 1.8, 2.4), ("나가", 2.4, 4)),
                   "请先把这边的门关好，然后我们大家一起出去看看。")
    backend = _FakeBackend("[0.1] 请先把这边的门关好 ‖ 닫고 ｜ 먼저\n[0.2] 然后我们大家一起出去看看。", "")
    split, = ss.llm_split_segments([seg], backend, source_language="ko", on_wait=None)
    assert len(backend.prompts) == 1 and "刀前词 ｜ 刀后词" in backend.prompts[0]
    assert split.ai_cut_words == {len("请先把这边的门关好"): ("닫고", "먼저")}
