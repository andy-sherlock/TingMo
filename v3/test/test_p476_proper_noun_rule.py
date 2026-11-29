"""P476：专有名词规则不再允许随手留英文，改按奈飞简中字幕规范。

旧规则「专有名词合理保留原文或音译」明文允许留英文；11-09 实验交付文件里，
逐段（A）一部 30 分钟的片子有 16-17 句把人名留成英文（Autumn、Kelly、Simone Biles…）。

新规则四条（奈飞简中规范 §2、§8、§17、§18）+ 一条防误伤：
  · 人名音译，名和姓之间加间隔号「·」；
  · 普通外语词一律译出；
  · 作品名用通行中文译名；
  · 品牌、店名在中国通行的留原名（Netflix 不能变「网飞」）；不通行的也留原名并用中文点明
    是什么（「Blue Bottle 咖啡馆」），不硬音译、不写括号并列（11-10 用户裁决）；「这家店」类代称不写进提示（⑦.23）；
  · 视频本身在讲某个外语词、说外语原话时，保留原文（30 分钟那部在教 spaz、ish、fib，
    欧洲女孩那部在说 Bonjour、Tak——这些翻掉了，意思就没了）。

逐段和上下文感知共用同一个小批函数和同一份规则常量，这里两条路、所有发请求的地方都查。
"""

from backend.translation import base as translation_base
from backend.translation import orchestrator as orch

RULES = translation_base.SHARED_TRANSLATION_RULES

TEXTS = ["My friend Simone Biles is here.", "Bonjour. Bonjour."]
# 第一次整批回答：第 1 条抄回原文 → 被中文检查拦下 → 对这一条逐句重试（第二个发请求的地方）。
# 这两句回答只用来把程序带到「逐句重试」那条路，不代表新规则下的正确译法
# （按新规则「说外语原话」可以保留 Bonjour，那种回答会被中文检查打回，管道 ⑦.13 记录）。
ANSWERS =["[0] 我的朋友西蒙·拜尔斯来了。\n[1] Bonjour。Bonjour。", "你好。你好。"]


class _ScriptedLLM(translation_base.LLMBackend):
    def __init__(self, answers):
        self._answers = list(answers)
        self.prompts = []

    @property
    def name(self):
        return "scripted-llm"

    @property
    def _api_url(self):
        return "https://example.invalid/v1/chat/completions"

    def _build_headers(self):
        return {"Content-Type": "application/json"}

    def _call_api_parse(self, response_data):
        return ""

    def _call_api_raw(self, prompt, max_tokens=8192):
        self.prompts.append(prompt)
        return self._answers[len(self.prompts) - 1], {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def _prompts(monkeypatch, reference=None):
    monkeypatch.setattr(orch.time, "sleep", lambda *_a: None)
    backend = _ScriptedLLM(ANSWERS)
    orch._translate_llm_per_batch(
        list(TEXTS), [backend], progress_callback=lambda *a: None, reference=reference,
    )
    return backend.prompts


def test_old_permissive_wording_is_gone():
    assert "保留原文或音译" not in RULES


def test_rule_follows_netflix_norms():
    assert "间隔号" in RULES and "·" in RULES          # 人名音译加间隔号
    assert "普通外语词" in RULES and "译出" in RULES    # 能译则译
    assert "作品名" in RULES and "通行" in RULES        # 作品名用通行译名
    assert "Netflix" in RULES                          # 通行品牌留原名，不变「网飞」
    assert "讲解" in RULES and "保留该词原文" in RULES      # 讲外语词 / 说外语原话时保留


def test_per_batch_every_request_carries_new_rule(monkeypatch):
    """逐段（A）：整批请求和逐句重试，两处都带新规则。"""
    prompts = _prompts(monkeypatch)
    assert len(prompts) == 2, "要真的走到整批 + 逐句重试两个发请求的地方"
    for p in prompts:
        assert RULES in p
        assert "保留原文或音译" not in p


def test_context_aware_every_request_carries_new_rule(monkeypatch):
    """上下文感知（C）：带参考材料走同一个函数，两处请求也都带新规则。"""
    ref = orch.FilmReference(
        summary="闺蜜聊天", terms={"Simone Biles": "西蒙·拜尔斯"},
        full_texts=list(TEXTS), positions=[0, 1],
    )
    prompts = _prompts(monkeypatch, reference=ref)
    assert len(prompts) == 2
    for p in prompts:
        assert "【人名与术语" in p, "确认走的是上下文感知那条路"
        assert RULES in p
        assert "保留原文或音译" not in p


def test_rule_examples_do_not_leak_test_film_answers():
    """规则里的举例不能正好是付费验收那三部片里的名字，否则等于把答案写进题目。"""
    for leaked in ("Simone", "Biles", "Autumn", "Kelly", "精酿", "Rhyme", "Trader"):
        assert leaked not in RULES


# ── 11-10 用户裁决（管道 ⑦.10）：店名按奈飞 §18「不要替换品牌名」，保留原名 + 中文点明是什么 ──

def test_shop_names_keep_original_with_chinese_label():
    """不通行的店名不硬音译（「维尔芙」观众不知道是什么，也没法拿去搜），保留原名并用中文点明是什么。"""
    rule = translation_base.PROPER_NOUN_RULE
    assert "不通行的音译" not in rule           # 我们自己加的、奈飞没有的那句，已删
    assert "保留原名" in rule and "点明" in rule
    assert "括号并列" in rule                    # 不要写成「维尔芙（Verve）」
    assert "间隔号" in rule and "普通外语词" in rule  # 人名、普通词的要求一点不松


def test_one_rule_two_places():
    """同一件事只有一份：翻译规则引用常量，不另抄一遍。"""
    assert translation_base.PROPER_NOUN_RULE in RULES


# ── ⑦.40 用户裁决（合同变更，推翻 8607d4c 的「人名表提示也带共享规则」）：
# 共享规则放进写表那一步，AI 把「（冰淇淋店名，保留原名）」这类批注写进表右栏，成品 11 处照抄（⑦.33）。
# 改成 11-09 旧提示只换一句（店名二），且必须和付费实验发出去的那份一字不差（⑦.34 发现 6：改 4 个字结果就翻面）。
# 下面这段 = 实验 `通读全片-店名二/calls.jsonl` 发出的提示里，字幕原文之前的全部文字。
GLOSSARY_PROMPT_HEAD = (
    "你是视频字幕预处理助手。完成以下两项任务，用 Markdown 标题分隔：\n\n"
    "## 术语表\n"
    "从以上字幕原文中提取所有专有名词（人名、地名、作品名、技术术语、组织名称等），"
    "给出统一的中文翻译；在中国通行的品牌（如 Netflix、YouTube）只写原名；"
    "其他品牌、店名保留原名，后面直接加中文说明它是什么（如 Blue Bottle 写成“Blue Bottle 咖啡馆”）。\n"
    "输出格式（每行一条）：原文 → 中文翻译\n"
    "只输出术语表，不加任何解释。如果没有术语，输出「无」。\n\n"
    "## 内容摘要\n"
    "阅读以上字幕原文，写一份简短的翻译参考摘要（中文，100字内）。\n"
    "包含：① 内容主题 ② 主要人物/角色 ③ 语气风格（正式/口语/搞笑等）\n"
    "不要翻译原文，只写摘要。\n\n"
)


def test_glossary_prompt_is_exactly_the_tested_wording():
    """K1：通读全片提示 = 实验原文 + 字幕原文，一个字都不能差。"""
    class _Capture:
        name = "capture"

        def __init__(self):
            self.prompt = None

        def translate_raw(self, prompt, max_tokens=4096):
            self.prompt = prompt
            return translation_base.TranslationResult(
                translated=["## 术语表\n无\n\n## 内容摘要\n闲聊"], backend_name="capture")

    llm = _Capture()
    orch._extract_terminology_and_summary(list(TEXTS), llm)
    assert llm.prompt == GLOSSARY_PROMPT_HEAD + "\n".join(TEXTS)


def test_glossary_prompt_does_not_carry_shared_rule():
    """K2：写人名表的提示不再带共享的专有名词规则（翻译请求照旧带，见 test_one_rule_two_places）。"""
    class _Capture:
        name = "capture"

        def __init__(self):
            self.prompt = None

        def translate_raw(self, prompt, max_tokens=4096):
            self.prompt = prompt
            return translation_base.TranslationResult(
                translated=["## 术语表\nTom Hanks → 汤姆·汉克斯\n\n## 内容摘要\n闲聊"],
                backend_name="capture")

    llm = _Capture()
    # 新合同只接收真实出现在原文里的名称；保留本测试对提示文字和解析的原有检查。
    terms, summary = orch._extract_terminology_and_summary([*TEXTS, "Tom Hanks arrived."], llm)
    assert translation_base.PROPER_NOUN_RULE not in llm.prompt
    assert "保留原名，后面直接加中文说明" in llm.prompt
    assert terms == {"Tom Hanks": "汤姆·汉克斯"} and summary == "闲聊", "人名表照样读得出来"


def test_rule_cannot_break_glossary_parser():
    """人名表按「##」切段、按「→ / -> / >」切每行；规则、店名二那句里出现这些符号会把表读坏。"""
    shop_line = GLOSSARY_PROMPT_HEAD.split("组织名称等），", 1)[1].split("\n", 1)[0]
    for text in (translation_base.PROPER_NOUN_RULE, shop_line):
        for bad in ("##", "→", "->", ">"):
            assert bad not in text


def test_film_reference_production_entry_sends_tested_prompt_and_keeps_terms():
    """生产入口：上下文感知先走 `_film_reference`（`_translate_llm_context_aware` 调它），
    发出的通读请求是店名二那份提示（⑦.40），读回的人名表进 FilmReference，再进每批参考。"""
    class _Capture:
        name = "capture"

        def __init__(self):
            self.prompts = []

        def translate_raw(self, prompt, max_tokens=4096):
            self.prompts.append(prompt)
            return translation_base.TranslationResult(
                translated=["## 术语表\nTom Hanks → 汤姆·汉克斯\nBlue Bottle → Blue Bottle 咖啡馆\n\n"
                            "## 内容摘要\n两个朋友闲聊"],
                backend_name="capture")

    llm = _Capture()
    texts = ["Tom Hanks went to Blue Bottle.", "Nice."]
    ref = orch._film_reference(texts, [0, 1], [llm])
    assert len(llm.prompts) == 1 and llm.prompts[0] == GLOSSARY_PROMPT_HEAD + "\n".join(texts)
    assert ref.terms == {"Tom Hanks": "汤姆·汉克斯", "Blue Bottle": "Blue Bottle 咖啡馆"}
    batch_ref = orch._reference_text_for_batch(ref, [0], texts[:1])
    assert "Blue Bottle → Blue Bottle 咖啡馆" in batch_ref, "店名带说明的表项能原样进每批参考"


# ── ⑦.23 用户裁决：「这家店」两句都删——AI 自己会判断要不要用代称，写进提示反而添乱 ──

def test_no_generic_term_instruction_anywhere(monkeypatch):
    """翻译请求（整批 + 逐句重试）、共享规则、人名表提示里都不再出现「这家店」「通称」。"""
    for text in (translation_base.PROPER_NOUN_RULE, RULES):
        assert "这家店" not in text and "通称" not in text
    for p in _prompts(monkeypatch):
        assert "这家店" not in p and "通称" not in p

    class _Capture:
        name = "capture"

        def __init__(self):
            self.prompt = None

        def translate_raw(self, prompt, max_tokens=4096):
            self.prompt = prompt
            return translation_base.TranslationResult(
                translated=["## 术语表\n无\n\n## 内容摘要\n闲聊"], backend_name="capture")

    llm = _Capture()
    orch._extract_terminology_and_summary(list(TEXTS), llm)
    head = llm.prompt.partition("## 内容摘要")[0]
    assert "这家店" not in head and "通称" not in head
    assert head == GLOSSARY_PROMPT_HEAD.partition("## 内容摘要")[0]
