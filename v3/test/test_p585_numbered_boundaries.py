"""润色文给模型看的编号，必须对应原识别里相邻两个词之间的真实边界。"""

import pytest

from backend.core import refined_alignment as alignment


def test_kana_name_replaced_by_kanji_only_exposes_outer_boundaries():
    words = ["そう", "だ", "よ。", "お", "さだ", "さん", "なら"]
    marked, ids = alignment.numbered_word_boundaries(words, "そうだよ。⏸0.9秒尾崎さんなら")
    assert marked == "そう【1】だ【2】よ。⏸0.9秒【3】尾崎【5】さん【6】なら"
    assert ids == {1, 2, 3, 5, 6}


def test_excludes_boundaries_with_ineligible_times_without_renumbering():
    words = ["先に", "海辺に", "着いた", "それから", "昼食"]
    marked, ids = alignment.numbered_word_boundaries(
        words, "先に海辺に着いた。それから昼食", eligible_ids={2, 3})
    assert marked == "先に海辺に【2】着いた。【3】それから昼食"
    assert ids == {2, 3}


@pytest.mark.parametrize(("words", "refined", "expected", "ids"), [
    (["同じ", "人間", "同じ", "人間"], "同じ人間、同じ人間。",
     "同じ【1】人間、【2】同じ【3】人間。", {1, 2, 3}),
    (["今", "立即", "出发"], "今出发", "今出发", set()),
    (["今", "出发"], "今立即出发", "今立即出发", set()),
    (["すぐ", "行け"], "尾崎です", "尾崎です", set()),
])
def test_only_adjacent_aligned_word_edges_get_ids(words, refined, expected, ids):
    assert alignment.numbered_word_boundaries(words, refined) == (expected, ids)
