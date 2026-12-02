"""P552 一行排轴黄金验收：用 V4 六份缓存逐屏对照冻结产物。"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.core import display_timeline as dt

EXP = Path(__file__).parent / 'display_data'
INV = EXP / '双行调查'
GOLD = json.loads((INV / 'V5基线-汉字口径-梯子关-六遍逐屏.json').read_text(encoding='utf-8'))
CASES = [(film, n) for film in ('新片', '新西兰', '欧洲女孩') for n in (1, 2)]


def test_v5_baseline_covers_all_six_inputs():
    assert set(GOLD['遍']) == {f'{film}-第{n}遍' for film, n in CASES}
    assert GOLD['_合计屏'] == sum(map(len, GOLD['遍'].values())) == 4485


@pytest.mark.parametrize('film,n', CASES)
def test_v5_screens_match_baseline(film, n):
    segs = json.loads((EXP / f'重排/{film}/V4-第{n}遍/显示输入.json').read_text(encoding='utf-8'))
    ents = dt.build_display_timeline([SimpleNamespace(**s) for s in segs])
    dt.assert_timeline_valid(ents, srt=True, ass=True)
    assert all('\n' not in e.text for e in ents), '永不双行：成品里还有换行'
    got = [[round(e.start, 2), round(e.end, 2), e.text, e.long_ok] for e in ents]
    assert got == GOLD['遍'][f'{film}-第{n}遍']
