"""G12 第三批 B · T-1～T-3：翻译提示词照顾切割（新2版，排版方案 §16）。

- T-1：排版规则只有一份（base.py 常量），在 `translate_batch` 里紧跟共享规则。
  逐段翻译和上下文感知都带这段规则。P552 改为每屏一行，V3.10-A 明确禁止译文内部换行。
- T-2（§16.9 红线落成测试）：AI 在新提示词下把一句拆成两行、多回一行 → 判条数不对 →
  同一付费 AI 整批重发 → 最终逐条对齐、不顺延。
- T-3：条数不对重发时有一行普通日志，验收能数出次数。
AI 全用受控替身，不联网。
"""

import json
import logging

import pytest

from backend.translation import base as translation_base
from backend.translation import orchestrator as orch
from test.test_p392_translation_protocol import _CannedLLM, _numbered

BLOCK = (
    "字幕翻译完后会按下面的规则排到屏幕上：每屏一行，最多 16 个汉字，只在意思完整的地方断开。请在不改变意思的前提下，让译文容易排版：\n"
    "- 意思第一：不许漏译、不许删细节，不许把前后条的内容挪进这一条；否定、数字、人名、人物关系必须准确。\n"
    "- 纯口头禅（如 um、like、you know）删掉后意思和情绪不变时，优先省去。\n"
    "- 嘴瓢改口：同一人立刻换说法、前半截没有新信息时，只保留改口后的完整意思（如 who lives— She sadly moved away，译为「可惜她搬走了」）。\n"
    "- 欲言又止或被打断：随后沉默、切镜头或换人接话，本人没有补完时，保留说出的内容，用「……」或「——」标出。\n"
    "- 长句在意思自然停顿的地方用逗号隔开，让每一小段尽量不超过 16 个汉字；超过了就再多断一处，不许为了变短删掉任何意思、细节或程度词（如\"最\"\"之一\"\"非常\"）。\n"
    "- 不要输出任何分段记号，也不要在译文内部自行插入换行符（\\n），只输出单行译文本身，用逗号自然断句。"
)


def test_t1_block_is_sent_right_after_shared_rules_in_per_segment_prompt():
    llm = _CannedLLM(_numbered(["一壶", "茶"]))
    llm.translate_batch(["a pot", "of tea."])
    prompt = llm.prompts[0]
    assert translation_base.LAYOUT_FRIENDLY_RULES == BLOCK
    assert f"{translation_base.SHARED_TRANSLATION_RULES}\n{BLOCK}\n" in prompt
    assert prompt.count(BLOCK) == 1


@pytest.mark.parametrize("context_aware", [False, True], ids=["per_segment", "with_context"])
def test_t1_both_modes_require_single_line_in_json_text(monkeypatch, context_aware):
    summary = "这是一段关于喝茶的对话。"

    def reply(prompt):
        if prompt.startswith("你是视频字幕预处理助手"):
            return f"## 术语表\n无\n\n## 内容摘要\n{summary}"
        return json.dumps({"subtitles": [{"index": 0, "text": "我们喝茶。"}]}, ensure_ascii=False)

    paid = _CannedLLM(reply)
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [paid])
    translated, failed, *_ = orch.translate_with_orchestrator(
        texts=["Let's have some tea."],
        api_keys=[{"platform": "deepseek", "key": "x"}],
        context_aware=context_aware,
        progress_callback=lambda *_args: None,
        name_state={},
    )

    assert translated == ["我们喝茶。"] and failed == []
    assert len(paid.prompts) == 1 + int(context_aware)
    prompt = paid.prompts[-1]
    assert (summary in prompt) is context_aware
    assert f"{translation_base.SHARED_TRANSLATION_RULES}\n{BLOCK}\n" in prompt
    assert prompt.count(BLOCK) == 1
    assert "只约束每条字幕的 text 字段，整个回复必须按下述 JSON 格式输出。" in prompt


def _run(monkeypatch, paid_raw):
    texts = [f"source {index}" for index in range(40)]
    paid = _CannedLLM(paid_raw)
    monkeypatch.setattr(orch, "_build_llm_backends", lambda _keys: [paid])
    translated, failed, _tokens, _splits, _failures = orch.translate_with_orchestrator(
        progress_callback=lambda *a: None,
        texts=texts, api_keys=[{"platform": "deepseek", "key": "x"}], context_aware=False)
    return paid, translated, failed


def test_t2_extra_split_line_triggers_whole_batch_resend_without_shifting(monkeypatch, caplog):
    calls = []

    def _paid_raw(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            # 第 17 条被 AI 从逗号处拆成两行，后面每条往后挪一格：40 条回来 41 行
            lines = [f"译文-{i}" for i in range(17)] + ["译文-17前半，", "译文-17后半"]
            lines += [f"译文-{i}" for i in range(18, 40)]
            return _numbered(lines)
        return _numbered([f"译文-{i}" for i in range(40)])

    with caplog.at_level(logging.INFO, logger="backend.translation.orchestrator"):
        paid, translated, failed = _run(monkeypatch, _paid_raw)

    assert BLOCK in paid.prompts[0]
    assert len(paid.prompts) == 2                       # 整批重发一次
    assert orch._PAID_BATCH_RETRY_CORRECTION in paid.prompts[1]
    assert translated == [f"译文-{i}" for i in range(40)]   # 逐条对齐，没有顺延
    assert failed == []
    # T-3：一行普通日志，验收时能数出「因条数不对重发」的次数
    assert sum("条数不对，整批重发" in r.getMessage() for r in caplog.records
               if r.levelno >= logging.INFO) == 1
