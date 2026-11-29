"""P556（2026-11-11 用户裁决 A「缺了才补问」，管道 ⑦.45、⑦.46）。

新西兰整片付费验证（⑦.43）：DeepSeek 通读全片写了 76 行表、没写摘要，程序把这张表整个扔掉，
悄悄换用 Key 列表第二家 Agnes 写的表翻完整片。规则改成：
  · 这家写出了有效表 → 就用这家的表，不换家；2026-11-21 后允许右边全部保留原名；
  · 有表没摘要 → 同一家再问一次，只问摘要（原提示「## 内容摘要」那一段原文 + 全片原文）；
  · 补问还是没有 → 用表、不带摘要，每批参考里不写【内容摘要】这一行，日志记一行；
  · 表和摘要都没有 → 同家重试一次，再按顺序尝试下一家。
"""
import logging

from backend.translation import base as translation_base
from backend.translation import orchestrator as orch

FILM = ["We went to Black Peak for ice cream.", "Then we met Sarah.", "It was fun."]
TABLE_ONLY = "## 术语表\nBlack Peak → Black Peak 冰淇淋店\nSarah → 莎拉\n"
SUMMARY_TASK = (
    "## 内容摘要\n"
    "阅读以上字幕原文，写一份简短的翻译参考摘要（中文，100字内）。\n"
    "包含：① 内容主题 ② 主要人物/角色 ③ 语气风格（正式/口语/搞笑等）\n"
    "不要翻译原文，只写摘要。\n\n"
)


class _Scripted:
    """按顺序回答 translate_raw；记下每次发出的提示。"""

    def __init__(self, name, answers):
        self.name = name
        self._answers = list(answers)
        self.prompts = []

    def translate_raw(self, prompt, max_tokens=4096):
        self.prompts.append(prompt)
        answer = self._answers[len(self.prompts) - 1] if len(self.prompts) <= len(self._answers) else ""
        return translation_base.TranslationResult(translated=[answer], backend_name=self.name)


def test_table_without_summary_keeps_this_backend_and_asks_summary_once():
    first = _Scripted("第一家", [TABLE_ONLY, "## 内容摘要\n两个朋友去吃冰淇淋的旅行视频，口语轻松。"])
    second = _Scripted("第二家", ["## 术语表\nSarah → 萨拉\n\n## 内容摘要\n别家的摘要。"])
    ref = orch._film_reference(FILM, [0, 1, 2], [first, second])
    assert second.prompts == [], "第一家写了表，就不许换家"
    assert len(first.prompts) == 2, "通读 1 次 + 补问摘要 1 次"
    assert first.prompts[1] == SUMMARY_TASK + "\n".join(FILM), "补问只用原提示的摘要那一段 + 全片原文"
    assert ref.terms == {"Black Peak": "Black Peak 冰淇淋店", "Sarah": "莎拉"}
    assert ref.summary == "两个朋友去吃冰淇淋的旅行视频，口语轻松。"


def test_summary_answer_without_heading_is_accepted():
    first = _Scripted("第一家", [TABLE_ONLY, "两个朋友去吃冰淇淋的旅行视频，口语轻松。"])
    ref = orch._film_reference(FILM, [0, 1, 2], [first])
    assert ref.summary == "两个朋友去吃冰淇淋的旅行视频，口语轻松。"


def test_still_no_summary_uses_table_without_summary_line(caplog):
    first = _Scripted("第一家", [TABLE_ONLY, "A short travel video."])
    second = _Scripted("第二家", ["## 术语表\nSarah → 萨拉\n\n## 内容摘要\n别家的摘要。"])
    with caplog.at_level(logging.INFO, logger=orch._log.name):
        ref = orch._film_reference(FILM, [0, 1, 2], [first, second])
    assert second.prompts == []
    assert ref.summary == "" and ref.terms["Black Peak"] == "Black Peak 冰淇淋店"
    batch_ref = orch._reference_text_for_batch(ref, [0], FILM[:1])
    assert "【内容摘要】" not in batch_ref, "没摘要就不写这一行"
    assert "Black Peak → Black Peak 冰淇淋店" in batch_ref
    assert any("只写了表" in r.getMessage() for r in caplog.records), "日志要记一行"


def test_table_with_summary_asks_only_once():
    first = _Scripted("第一家", [TABLE_ONLY + "\n## 内容摘要\n两个朋友去吃冰淇淋。"])
    ref = orch._film_reference(FILM, [0, 1, 2], [first])
    assert len(first.prompts) == 1, "有表有摘要不补问"
    assert ref.summary == "两个朋友去吃冰淇淋。"
    assert "【内容摘要】两个朋友去吃冰淇淋。" in orch._reference_text_for_batch(ref, [0], FILM[:1])


def test_original_language_table_is_kept_and_summary_asked_from_same_backend():
    first = _Scripted("第一家", ["## 术语表\nBlack Peak → Black Peak\nSarah → Sarah\n",
                              "## 内容摘要\n第一家的旅行简介。"])
    second = _Scripted("第二家", ["## 术语表\nSarah → 莎拉\n\n## 内容摘要\n第二家写的摘要，旅行视频。"])
    ref = orch._film_reference(FILM, [0, 1, 2], [first, second])
    assert len(first.prompts) == 2, "全原文写法也是有效表，缺简介时同家补问"
    assert second.prompts == []
    assert ref.terms == {"Black Peak": "Black Peak", "Sarah": "Sarah"}
    assert ref.summary == "第一家的旅行简介。"


def test_no_table_no_summary_anywhere_returns_none():
    first = _Scripted("第一家", [""])
    second = _Scripted("第二家", ["## 术语表\n无\n"])
    assert orch._film_reference(FILM, [0, 1, 2], [first, second]) is None


def test_glossary_prompt_still_carries_summary_task_unchanged():
    """A1：通读提示里的摘要那一段，和补问用的是同一段文字，一个字不改。"""
    first = _Scripted("第一家", [TABLE_ONLY + "\n## 内容摘要\n摘要。"])
    orch._film_reference(FILM, [0, 1, 2], [first])
    assert first.prompts[0].endswith(SUMMARY_TASK + "\n".join(FILM))


def test_production_entry_table_only_then_summary_ask(monkeypatch):
    """用户在界面选「上下文感知」→ `_translate_llm_context_aware`：第一家只写表 → 补问摘要 →
    每批参考带这家的表和补问来的摘要；第二家一次都没被问。"""
    from test.test_p500_step5_context_aware_small_batch import _FakeLLM, _run, _reference_of, FILM as FILM12
    answers = iter(["## 术语表\nSarah → 莎拉\nQueenstown → 皇后镇\n",
                    "## 内容摘要\n新西兰旅行视频，朋友之间的口语对话。"])
    first = _FakeLLM("第一家", summary=lambda _p: next(answers))
    second = _FakeLLM("第二家")
    _run([first, second], monkeypatch=monkeypatch)
    assert len(first.summary_prompts()) == 2 and second.prompts == []
    assert first.summary_prompts()[1] == SUMMARY_TASK + "\n".join(FILM12)
    ref = _reference_of(first.batch_prompts()[0])
    assert "【内容摘要】新西兰旅行视频，朋友之间的口语对话。" in ref
    assert all("Sarah → 莎拉" in _reference_of(p) for p in first.batch_prompts() if "Sarah" in p)
