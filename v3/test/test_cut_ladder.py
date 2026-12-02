"""P552 源头一行排轴：六份冻结结果、真实词边界和宽快残留。"""
from functools import lru_cache
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.core import display_timeline as dt

EXP = Path(__file__).parent / 'display_data'
INV = EXP / '双行调查'
EPS = 1e-9

FROZEN = {
    '靶子清单-汉字口径.json': '75b0704c54936239b7b5203be18a12abacb8514ebdb8bf5cbd89f516f7a312db',
    '冻结答案清单-汉字口径.json': 'd5a781553e512d859b439a00d25c15b95d65740fe3fab4a15a67e9d5cab0f98f',
    'V5基线-汉字口径-梯子关-六遍逐屏.json': 'a0ce4ab1e9a95ef6c9238870a5481c724a3e1c34a671336202d99023deb0ce6a',
    '基线违规名单-汉字口径.json': '987609a17b9d9c66a0f277554de0e5751ab607772a396ac4c28a463de3ffd8be',
}
INPUT_SHA256 = {
    '新片-第1遍': '1beb9764a92f3b8d7d39deb9f041a9ce7e5347a5a4fc47a91d34a4dc7cffbcbc',
    '新片-第2遍': '09e56bb1a080a5fdc02c9b50d8b18c5806c7923eee3412eb39b2c0cd3cf3b009',
    '新西兰-第1遍': '2dead4ed32bc3daa3fdb7ff58ef26dc2d04be0024cd32881401fee84e6d660a2',
    '新西兰-第2遍': 'e09bf50389f251eb8f1aa24d0aa572eba910a0eb4a83a0f66549cffcd12bbd47',
    '欧洲女孩-第1遍': '3cef124c63a886fd4b53ffe03a46b07bc858680929891972bcceca2ff270ca3d',
    '欧洲女孩-第2遍': '5bf74b6612f71561b9a3aad217b2486192bb13b148f2bd0f32499da60897ac62',
}
FINGERPRINT = ('209d5249fdf6a0e9a32ce20edcc693aea3c73620b47368e5619fb50284d5d8aa', 4485)
DUNHAO_EXPECTED = {
    '新片-第1遍': 15, '新片-第2遍': 14,
    '新西兰-第1遍': 3, '新西兰-第2遍': 4,
    '欧洲女孩-第1遍': 10, '欧洲女孩-第2遍': 7,
}
WIDE_ESTIMATES = {
    ('新片-第1遍', 898.68): 25.5,
    ('新西兰-第1遍', 274.30): 28.0,
    ('新西兰-第1遍', 929.22): 23.5,
}
VIOLATION_KINDS = ('短于0.84秒', '长于7秒', '每秒汉字大于9')


def _load(name):
    path = INV / name
    assert path.is_file(), f'冻结文件不在：{path}'
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FROZEN[name], f'{name} 指纹变了——冻结文件被改过'
    return json.loads(raw)


def _input_path(key):
    film, n = key.split('-第')
    return EXP / f'重排/{film}/V4-第{n}/显示输入.json'


def _load_segments(key):
    return [SimpleNamespace(**s) for s in json.loads(_input_path(key).read_bytes())]


@lru_cache(maxsize=None)
def _replay(key):
    rep = dt.TimelineReport()
    return dt.build_display_timeline(_load_segments(key), report=rep), rep


def _violation_key(row):
    return row['片'], row['遍'], row['开始秒']


def test_frozen_files_match_their_hashes():
    for name in FROZEN:
        _load(name)


def test_the_six_display_inputs_are_unchanged():
    for key, want in INPUT_SHA256.items():
        assert hashlib.sha256(_input_path(key).read_bytes()).hexdigest() == want, f'{key} 的显示输入被改过'


def test_output_fingerprint_pins_where_every_cut_lands():
    rows = []
    for key in sorted(INPUT_SHA256):
        ents, rep = _replay(key)
        rows.append([key, [[repr(e.start), repr(e.end), e.text, e.long_ok] for e in ents],
                     [[repr(x) for x in r] for r in rep.unsplit_wide_screens]])
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert (digest, sum(len(r[1]) for r in rows)) == FINGERPRINT, '六遍精确输出及账本指纹变了'


def test_ladder_speed_counts_han_only_and_differs_from_the_width_speed():
    assert dt._han_speed(0.0, 1.0, "甲乙 丙丁") == dt._han_speed(0.0, 1.0, "甲乙丙丁") == 4.0
    assert dt._han_speed(0.0, 1.0, "甲乙 abc 丙丁，") == 4.0
    assert dt._screen_reading_speed(0.0, 1.0, "甲乙 abc 丙丁，") > 4.0


def test_frozen_targets_and_answer_cover_every_reported_wide_or_fast_screen():
    frozen = _load('靶子清单-汉字口径.json')
    by_key = {_violation_key(row): row for row in frozen}
    categories = {'仅超宽': [], '仅超速': [], '超宽且超速': []}
    seen = set()
    assert len(by_key) == len({row['编号'] for row in frozen}) == len(frozen) == 192
    for key in INPUT_SHA256:
        film, n = key.split('-第')
        n = int(n.rstrip('遍'))
        ents, rep = _replay(key)
        ledger = []
        for e in ents:
            count = dt._han_count(e.text)
            speed = count / (e.end - e.start)
            wide, fast = count > 16, speed > 9 + EPS
            if not (wide or fast):
                continue
            spot = (film, n, round(e.start, 2))
            row = by_key[spot]
            seen.add(spot)
            ledger.append((e.start, count, speed))
            assert row['现在的字幕(一行)'] == e.text
            assert row['汉字数'] == count and row['每秒汉字'] == round(speed, 2)
            assert row['时长秒'] == round(e.end - e.start, 2)
            assert row['旧字宽'] == dt._units(e.text)
            category = '超宽且超速' if wide and fast else '仅超宽' if wide else '仅超速'
            categories[category].append(row['编号'])
        assert rep.unsplit_wide_screens == ledger, f'{key} 的宽快账本有遗漏或重复'
    assert seen == by_key.keys()
    answer = _load('冻结答案清单-汉字口径.json')
    assert tuple(map(len, categories.values())) == (158, 32, 2)
    assert categories == {key: answer[key] for key in categories}


def test_timed_violations_match_the_frozen_list():
    targets = {_violation_key(row): row['编号'] for row in _load('靶子清单-汉字口径.json')}
    observed = {kind: [] for kind in VIOLATION_KINDS}
    for key in INPUT_SHA256:
        film, n = key.split('-第')
        n = int(n.rstrip('遍'))
        ents, _rep = _replay(key)
        for e in ents:
            span = e.end - e.start
            flags = (span < .84 - .0015, span > 7 + .0015, dt._han_speed(e.start, e.end, e.text) > 9 + EPS)
            for kind, flag in zip(VIOLATION_KINDS, flags):
                if flag:
                    start = round(e.start, 2)
                    observed[kind].append({'片': film, '遍': n, '开始秒': start,
                                           '时长': round(span, 2), 'long_ok': e.long_ok,
                                           '靶子编号': targets.get((film, n, start))})
    frozen = _load('基线违规名单-汉字口径.json')
    assert observed == {kind: frozen[kind] for kind in VIOLATION_KINDS}
    assert tuple(map(len, observed.values())) == (2, 6, 34)
    assert len({_violation_key(row) for group in observed.values() for row in group}) == 41
    assert all(row['long_ok'] for row in observed['长于7秒'])


@pytest.mark.parametrize('key', INPUT_SHA256)
def test_replay_conserves_text_with_only_listed_trailing_dunhao_removed(key):
    # 标点渲染另有合同。保留正文与所有顿号，旧规则只允许屏尾少一个顿号。
    def visible(text):
        return ''.join(c for c in text if c.isalnum() or c == '、')

    original = ''.join(visible(segment.zh) for segment in _load_segments(key))
    offset = lost_dunhao = 0
    ents, _rep = _replay(key)
    for e in ents:
        text = visible(e.text)
        assert '\n' not in e.text
        assert original.startswith(text, offset), (key, e.start, e.text)
        offset += len(text)
        if original[offset:offset + 1] == '、':
            offset += 1
            lost_dunhao += 1
    assert offset == len(original)
    assert lost_dunhao == DUNHAO_EXPECTED[key]


def test_no_new_display_width_estimate_over_22_5_or_screen_over_20_han():
    observed = {}
    for key in INPUT_SHA256:
        ents, _rep = _replay(key)
        for e in ents:
            assert dt._han_count(e.text) <= 20, (key, e.start, e.text)
            width = dt._units(e.text)
            if width > 22.5 + EPS:
                observed[(key, round(e.start, 2))] = width
    # 22.5 是旧字宽估算。精确记录超限位置和宽度，继续拦截新增宽屏。
    assert observed == WIDE_ESTIMATES


def test_unsplittable_screen_leaves_a_log_line(caplog):
    rep = dt.TimelineReport()
    with caplog.at_level(logging.INFO, logger=dt._log.name):
        dt.build_display_timeline(_load_segments('新西兰-第2遍'), report=rep)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith('一行排轴：')]
    assert len(lines) == len(rep.unsplit_wide_screens) > 0
    for line, (start, count, speed) in zip(lines, rep.unsplit_wide_screens):
        assert f'第 {start:.2f} 秒' in line
        assert f'{count} 个汉字' in line and f'每秒 {speed:.2f} 个' in line


# 窗口、段长、词缝沿用生产选点入口。每个拒绝案例配同变量的合法对照。
C_RIGHT_FAST = '我们去超市买东西，然后我们一起回家做饭再看会儿电视'
C_LEFT_FAST = '我们今天先去超市买了很多的东西，回家做饭吧'
C_TOO_WIDE = '我们今天先去超市买了很多新鲜好吃的东西，然后回家做饭'
C_FITS = '我们今天先去超市买了很多东西，然后回家做饭'
SHORT = '先去超市买东西，然后回家做饭'


def _words(times):
    return [{'word': f'w{i}', 'start': s, 'end': e} for i, (s, e) in enumerate(times)]


def _span(n, a, b):
    step = (b - a) / n
    return [(a + i * step, a + (i + .9) * step) for i in range(n)]


def _pick(text, start, end, times, positions=None, *, word_seams=False, recursive=False):
    return dt._pick_single_line_cut(start, end, text, _words(times), False, False,
                                   candidates=positions, word_seams=word_seams, recursive=recursive)


def test_right_half_too_fast_rejects_the_cut():
    left = _span(6, 12.0, 12.3)
    assert _pick(C_RIGHT_FAST, 12.0, 15.0, left + _span(8, 13.6, 14.95)) is None
    assert _pick(C_RIGHT_FAST, 12.0, 15.0, left + _span(8, 13.0, 14.95)) is not None


def test_left_half_too_fast_rejects_the_cut():
    left = _span(8, 12.0, 12.5)
    assert _pick(C_LEFT_FAST, 12.0, 15.0, left + _span(3, 12.95, 13.3)) is None
    assert _pick(C_LEFT_FAST, 12.0, 15.0, left + _span(3, 13.8, 14.9)) is not None


def test_an_illegal_first_cut_does_not_poison_a_later_cut():
    text = '买很多东西，然后回家做饭，再看一会儿电视节目'
    squeezed = [(12.0, 12.018), (12.02, 12.29), (12.32, 12.365), (12.37, 12.415), (12.42, 12.438),
                (12.44, 12.71), (12.74, 12.758), (12.76, 12.778), (12.78, 13.05), (13.08, 13.35),
                (13.38, 13.425), (13.43, 13.79)]
    flat, cuts = dt._segment_cuts(text)
    assert _pick(flat, 12.0, 15.0, squeezed, cuts[:1]) is None
    assert _pick(flat, 12.0, 15.0, squeezed, cuts[1:]) is not None
    assert _pick(flat, 12.0, 15.0, _span(12, 12.0, 14.9), cuts[:1]) is not None
    assert _pick(text, 12.0, 15.0, squeezed)[0] == cuts[1]


def test_three_unit_fragment_is_not_accepted_to_gain_a_cut():
    text = '好的啊，我们去超市买东西，然后回家做饭'
    times = _span(18, 12.0, 16.0)
    flat, cuts = dt._segment_cuts(text)
    assert _pick(flat, 12.0, 16.0, times, cuts[:1]) is None
    assert _pick(text, 12.0, 16.0, times)[0] == cuts[1]


def test_a_short_window_does_not_fit_two_minimum_display_intervals():
    text = '看风景等等之前，先调整一下'
    assert _pick(text, 10.0, 11.28, _span(8, 10.0, 11.28)) is None
    assert _pick(text, 10.0, 14.0, _span(8, 10.0, 14.0)) is not None


def test_left_half_shorter_than_minimum_is_refused():
    assert _pick(SHORT, 12.0, 15.0, _span(10, 12.0, 12.5)) is None
    assert _pick(SHORT, 12.0, 15.0, _span(10, 12.0, 13.5)) is not None


def test_rebalance_refuses_a_half_longer_than_seven_seconds():
    times = _span(10, 12.0, 13.2)
    assert _pick(SHORT, 12.0, 21.0, times) is None
    assert _pick(SHORT, 12.0, 19.0, times) is not None


def test_rebalance_refuses_a_half_longer_than_sixteen_han():
    assert dt._han_count(C_TOO_WIDE.split('，')[0]) == 19
    assert _pick(C_TOO_WIDE, 12.0, 15.0, _span(12, 12.0, 14.9)) is None
    assert _pick(C_FITS, 12.0, 15.0, _span(12, 12.0, 14.9)) is not None


def test_english_letters_do_not_count_toward_sixteen_han():
    text = "我在Trader Joe's Whole Foods买了很多东西，然后我们回家做饭了"
    comma = text.index('，') + 1
    assert dt._units(text[:comma]) > 16 and dt._han_count(text[:comma]) == 8
    assert _pick(text, 0.0, 4.0, _span(14, 0.0, 4.0), [comma])[0] == comma


def test_rescue_is_allowed_only_above_twenty_han(monkeypatch):
    long_text = '我们今天先去超市买了很多的东西，然后我们再回家做饭吧'
    comma = long_text.index('，') + 1
    assert dt._han_count(long_text) > 20
    times = _span(8, 12.0, 12.5) + _span(3, 13.58, 14.55)
    monkeypatch.setattr(dt, '_jieba_bounds', lambda _text: set())
    assert _pick(long_text, 12.0, 14.6, times, [comma], recursive=True) is None
    cut = _pick(long_text, 12.0, 14.6, times, [comma], recursive=True, word_seams=True)
    assert cut is not None and cut[0] == comma
    assert 9 < max(dt._han_speed(12.0, cut[2], long_text[:comma]),
                   dt._han_speed(cut[3], 14.6, long_text[comma:])) <= 10 + EPS


def test_unpunctuated_long_text_uses_a_word_seam():
    text = '我们先去超市买很多东西然后回家做饭再整理客厅'
    assert dt._han_count(text) > 20 and dt._segment_cuts(text)[1] == []
    assert _pick(text, 12.0, 16.0, _span(12, 12.0, 15.9)) is None
    cut = _pick(text, 12.0, 16.0, _span(12, 12.0, 15.9), word_seams=True)
    assert cut is not None and cut[0] in dt._jieba_bounds(text)


def test_when_two_cuts_are_legal_the_gentler_one_is_chosen():
    text = '我们先去超市买东西，然后回家做饭，再看一会儿电视吧'
    times = [(12.0, 12.09), (12.1, 12.325), (12.35, 12.575), (12.6, 12.825), (12.85, 13.57), (13.65, 14.1),
             (14.15, 14.177), (14.18, 14.9), (14.98, 15.07), (15.08, 15.107), (15.11, 15.335), (15.36, 15.387)]
    flat, cuts = dt._segment_cuts(text)
    choices = [_pick(flat, 12.0, 15.49, times, [p]) for p in cuts]
    assert all(choices)
    winner = _pick(text, 12.0, 15.49, times)
    assert winner == choices[1]
    worst = [max(dt._han_speed(12.0, c[2], flat[:c[0]]), dt._han_speed(c[3], 15.49, flat[c[0]:]))
             for c in choices]
    assert worst[1] < worst[0]
