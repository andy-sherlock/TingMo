"""汉字口径（用户 2026-10-12 定）：字数 = 去掉标点后的中文汉字个数；读速 = 汉字数 ÷ 这一屏显示的秒数。

是否超宽、单行目标与拆分读速只数汉字。最小半段按可见文字的阅读单位计算，以免误判中英混排。
"""
from backend.core import display_timeline as dt


def _words(n, start, end):
    step = (end - start) / n
    return [{"word": f"w{i}", "start": start + i * step, "end": start + i * step + step * 0.9}
            for i in range(n)]


def test_han_count_counts_only_chinese_characters():
    assert dt._han_count("我昨天在Costco买了三箱牛奶") == 10
    assert dt._han_count("你好，世界！ 2024 abc\n再见？") == 6        # 标点、空格、数字、字母、换行都不算


def test_han_speed_is_han_chars_per_second():
    assert dt._han_speed(1.0, 3.0, "我昨天在Costco买了三箱牛奶") == 5.0
    assert dt._han_speed(1.0, 1.0, "你") == 0.0                      # 零时长不除零


def test_ladder_is_needed_by_han_count_and_han_speed():
    t109 = "如果你们记得我那期Trader Joe's的视频"                      # 12 个汉字，旧字宽 18
    assert dt._units(t109) > 16 and dt._han_count(t109) == 12
    assert dt._ladder_needed(t109, 0.0, 3.0) is False                # 汉字 ≤16 且读速 4/秒：一行放得下
    assert dt._ladder_needed("一二三四五六七八九十甲乙丙丁戊己", 0.0, 9.0) is False   # 恰好 16 个：不算超
    assert dt._ladder_needed("一二三四五六七八九十甲乙丙丁戊己庚", 0.0, 9.0) is True   # 17 个：超
    assert dt._ladder_needed("一二三四五六七八九", 0.0, 1.0) is False                 # 恰好每秒 9：不算快
    assert dt._ladder_needed("一二三四五六七八九十", 1.0, 2.0 - 1e-6) is True          # 每秒 10：快


NAMES = "我在Trader Joe's Whole Foods买了很多东西，然后我们回家做饭了"


def test_english_names_do_not_make_a_block_too_wide_or_too_fast():
    flat, cuts = dt._segment_cuts(NAMES)
    p = flat.index("，") + 1
    assert p in cuts
    assert dt._units(flat[:p]) > 16 and dt._han_count(flat[:p]) == 8     # 旧口径嫌宽，汉字口径放得下
    words = _words(14, 0.0, 2.0)
    cut = dt._pick_single_line_cut(0.0, 2.0, flat, words, False, False, candidates=[p])
    assert cut is not None and cut[0] == p
    assert dt._han_speed(0.0, cut[2], flat[:p]) <= dt.READING_CPS
    assert dt._units(flat[:p]) / cut[2] > dt.READING_CPS


def test_cut_floor_counts_reading_units_and_rebalance_cap_counts_han():
    text = "好的啊 OK，我们去超市买很多东西然后回家"
    p = text.index("，") + 1
    assert dt._han_count(text[:p]) == 3 and dt._units(text[:p]) < 5
    words = _words(14, 0.0, 5.0)
    assert dt._pick_single_line_cut(0.0, 5.0, text, words, False, False, candidates=[p]) is None
    mixed = text.replace("OK", "Trader Joe's Whole Foods")
    assert dt._pick_single_line_cut(0.0, 5.0, mixed, words, False, False,
                                    candidates=[mixed.index("，") + 1]) is not None

    text = "我们先去超市，然后回家做饭再看一会儿电视节目然后睡觉"
    p = text.index("，") + 1
    assert dt._han_count(text[p:]) > 16
    words = _words(14, 0.0, 9.0)
    assert dt._pick_single_line_cut(0.0, 9.0, text, words, False, False, candidates=[p]) is None
    assert dt._pick_single_line_cut(0.0, 9.0, text, words, False, False,
                                    candidates=[p], recursive=True) is not None
