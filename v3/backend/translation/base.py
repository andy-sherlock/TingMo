"""TranslationBackend ABC — all translation engines follow this contract."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from http.client import BadStatusLine, IncompleteRead
import json
import re
import socket
import ssl
import urllib.error
import unicodedata

from backend.core.refined_alignment import HAN, HANGUL, has_unspaced_script


FAILED_TRANSLATION = "[翻译失败]"
# P476：专有名词怎么处理，只有这一份，只给翻译请求（SHARED_TRANSLATION_RULES）引用，别处不许再抄。
# 上下文感知「通读全片写人名表」的提示不引用它（⑦.40 用户裁决：放进写表那一步，AI 会把
# 「保留原名」批注写进表、成品照抄），那边只有一句店名的话，见 orchestrator._extract_terminology_and_summary。
# 参照奈飞简中字幕规范 §2 人名、§8 外语词、§17 作品名、§18 品牌（「不要替换品牌名」）。
# 人名表按「##」切段、按「→ / -> / >」切行，这里不许出现这些符号。
PROPER_NOUN_RULE = (
    "专有名词按中文字幕惯例处理：外国人名（含宠物名）音译，名和姓之间加间隔号“·”，"
    "如 Tom Hanks 译为“汤姆·汉克斯”；普通外语词一律译出，不留英文；"
    "作品名（书、剧、电影、歌）用通行中文译名，没有通行译名就意译并加书名号；"
    "品牌、店名在中国通行的（如 Netflix、YouTube）保留原名；"
    "不通行的也保留原名，并用中文点明它是什么（如“Blue Bottle 咖啡馆”），"
    "不要硬音译，也不要写成“中文（英文）”的括号并列。"
    "只有视频本身在讲解某个外语词、或说外语原话时，才保留该词原文。"
)
SHARED_TRANSLATION_RULES = (
    "遵循调用方要求的口语、正式或幽默风格；"
    "根据上下文处理多义词；"
    + PROPER_NOUN_RULE
    + "clock/watch 在询问时间时通常译为“表”；"
    "只有明确指实体钟、钟楼或报时装置时，才译为“钟”或“钟楼”。"
)
# 翻译小批共用的排版规则。P552 采用一行一屏，字幕换屏由排轴处理。
LAYOUT_FRIENDLY_RULES = (
    "字幕翻译完后会按下面的规则排到屏幕上：每屏一行，最多 16 个汉字，只在意思完整的地方断开。请在不改变意思的前提下，让译文容易排版：\n"
    "- 意思第一：不许漏译、不许删细节，不许把前后条的内容挪进这一条；否定、数字、人名、人物关系必须准确。\n"
    "- 纯口头禅（如 um、like、you know）删掉后意思和情绪不变时，优先省去。\n"
    "- 嘴瓢改口：同一人立刻换说法、前半截没有新信息时，只保留改口后的完整意思（如 who lives— She sadly moved away，译为「可惜她搬走了」）。\n"
    "- 欲言又止或被打断：随后沉默、切镜头或换人接话，本人没有补完时，保留说出的内容，用「……」或「——」标出。\n"
    "- 长句在意思自然停顿的地方用逗号隔开，让每一小段尽量不超过 16 个汉字；超过了就再多断一处，不许为了变短删掉任何意思、细节或程度词（如\"最\"\"之一\"\"非常\"）。\n"
    "- 不要输出任何分段记号，也不要在译文内部自行插入换行符（\\n），只输出单行译文本身，用逗号自然断句。"
)
_NUMBERED_TRANSLATION_RE = re.compile(r"^\s*\[(\d+)\]\s*(.*)$")
_BRACKET_NUMBER_RE = re.compile(r"\[\s*\d+(?:\.\d+)?\s*\]")
_NUMBER_CONTROL_ONLY_RE = re.compile(r"^(?:\[\s*\d+(?:\.\d+)?\s*\]\s*[:：,，、;；.\-—]*\s*)+$")
_PURE_PROPER_NAME_RE = re.compile(
    r"^[A-Z][A-Za-z0-9]*(?:['’.-][A-Za-z0-9]+)*"
    r"(?:\s+[A-Z][A-Za-z0-9]*(?:['’.-][A-Za-z0-9]+)*){0,3}$"
)
_COMMON_SUBTITLE_NON_NAME_WORDS = frozenset(
    {
        "i", "you", "he", "she", "it", "we", "they",
        "me", "him", "her", "us", "them",
        "what", "who", "where", "when", "why", "how",
        "yeah", "yes", "no", "ok", "okay",
        "hello", "hi", "hey", "thanks", "thank", "please", "sorry",
        "monday", "tuesday", "wednesday", "thursday", "friday",
        "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december",
        "right", "sure", "wow", "oh", "ah", "uh", "um", "hmm", "well",
        "cool", "nice", "fine", "great", "awesome", "amazing", "really",
        "seriously", "exactly", "absolutely", "maybe", "probably",
        "stop", "wait", "look", "listen", "come", "go", "run", "move",
        "hold", "watch", "help", "leave", "stay", "sit", "stand", "turn",
        "take", "give", "get", "let",
        "man", "guys", "dude", "god", "damn", "shit", "fuck",
        "good", "morning", "afternoon", "evening", "night", "bye", "goodbye",
    }
)
_LATIN_LETTERS = "A-Za-zÀ-ÖØ-öø-ÿĀ-ɏ\u1e00-\u1eff"
_LATIN_TOKEN = re.compile(rf"[{_LATIN_LETTERS}0-9]+(?:[-'’][{_LATIN_LETTERS}0-9]+)*")
_LATIN_PHRASE = re.compile(rf"{_LATIN_TOKEN.pattern}(?:[ \t]+{_LATIN_TOKEN.pattern})+")
_ENGLISH_SUBTITLE_ALLOWLIST = frozenset(
    "ok ai tv op ed bgm vip diy ceo app ffmpeg pc mp usb hd hdmi led "
    "m km kg g mg cm mm ml l hz khz mhz ghz fps px p s ms h min gb mb kb db am pm".split()
)
_QUOTED_TEXT = re.compile(
    r'“[^”\n]*”|‘(?:[^’\n]|(?<=[A-Za-z])’(?=[A-Za-z]))*’|「[^」\n]*」|『[^』\n]*』|《[^》\n]*》'
    r'|"[^"\n]*"|(?<![A-Za-z])\'(?:[^\'\n]|(?<=[A-Za-z])\'(?=[A-Za-z]))*\'(?![A-Za-z])'
)
_ENGLISH_TITLE = re.compile(
    r"(?<![A-Za-z0-9])(?:Can[ \t]+you[ \t]+feel|"
    rf"[A-Z][{_LATIN_LETTERS}]*[ \t]+(?:de|del|van|von|of(?: the)?)[ \t]+[A-Z][{_LATIN_LETTERS}]*)(?![A-Za-z0-9])"
)
_TEACHING_PREFIX = re.compile(r"(?:单词|词汇|短语|拼作|读作|念作|英语里的?|英文里的?)\s*$")
_TEACHING_SUFFIX = re.compile(
    r"\s*(?:这个(?:单词|词(?:语|汇)?|短语)|(?:的)?(?:意思是|意思为|含义是|发音|拼写|用法)|意为|译为)"
)
_SOURCE_DEFINITION = re.compile(
    r"(?:^|[.!?:;])\s*(?:an?\s+|the\s+)?([a-z]+)\s+(?:means|refers to|stands for|is\s+(?:an?|the))\b",
    re.IGNORECASE,
)
_DEFINITION_SUFFIX = re.compile(r"\s*(?:就是|是指|指的是|等于|是)")


def _english_glossary_words(phrases) -> set[str]:
    return {word.lower() for phrase in phrases for word in _LATIN_TOKEN.findall(phrase)}


def _untranslated_english_word(text: str, *, source: str = "", allowed_words=()) -> str | None:
    """只查中文译文里的小写英文词，完整引语、词例、专名和型号照常保留。"""
    if not HAN.search(text) or not re.search(r"[a-z]", text):
        return None
    text = unicodedata.normalize("NFC", text)
    cited_words = set()

    def strip_quotation(match):
        # 引号里的整句中文也可能漏译，只跳过纯外语引语。
        if HAN.search(match[0]):
            return match[0]
        cited = match[0][1:-1].strip(" \t,.;:!?")
        if _LATIN_TOKEN.fullmatch(cited):
            cited_words.add(cited.lower())
        return " "

    text = _QUOTED_TEXT.sub(strip_quotation, text)
    text = _ENGLISH_TITLE.sub(" ", text)
    if has_unspaced_script(source) or HANGUL.search(source):
        # 原句确实夹唱/说了一串英语时，允许原样保留那一串，例如「… Time to go …」。
        source_phrases = {m[0] for m in _LATIN_PHRASE.finditer(source) if m[0][0].isupper()}
        text = _LATIN_PHRASE.sub(lambda m: " " if m[0] in source_phrases else m[0], text)
    defined_words = {word.lower() for word in _SOURCE_DEFINITION.findall(source)}
    for match in _LATIN_TOKEN.finditer(text):
        word = match[0]
        if not (word.isascii() and word.islower() and word.isalpha()):
            continue
        if word in allowed_words or word in _ENGLISH_SUBTITLE_ALLOWLIST or word in cited_words:
            continue
        if (_TEACHING_PREFIX.search(text[:match.start()]) or _TEACHING_SUFFIX.match(text, match.end())
                or (word in defined_words and _DEFINITION_SUFFIX.match(text, match.end()))):
            continue
        return word
    return None


def _is_unchanged_marked_english(source: str, translated: str) -> bool:
    """纯外语原话或歌词有明确引号/音符时，允许原样交付。"""
    source = source.strip()
    return (source == translated.strip() and not HAN.search(source)
            and bool(_LATIN_TOKEN.search(source))
            and (source.startswith(("♪", "♫", "♬")) or bool(_QUOTED_TEXT.fullmatch(source))))


_HIGH_CONFIDENCE_REVIEW_PATTERNS = (
    re.compile(r"版本\s*[AB]", re.IGNORECASE),
    re.compile(r"选\s*[AB]", re.IGNORECASE),
    re.compile(r"选择\s*[AB]", re.IGNORECASE),
    re.compile(r"字幕质量审查员"),
    # 只收「审校流程词」——这些词正常字幕几乎不会用来起头。
    #
    # 曾经试过把「原文」「点评」也加进来（P404 第四轮），已撤回：它们是普通词汇，
    # 视频里真的会有人说「原文：Hello」「点评：这很好。」，加进来等于删用户字幕。
    # 不要再往这张表里加普通词。
    #
    # 行首容忍 Markdown 强调、项目符号、序号——模型极爱加这些装饰，
    # 「**建议：**」「1. 建议：」都必须照拦。
    re.compile(
        r"(?:^|\n)\s*"
        r"(?:[-*•·]\s*|\d+[.、)]\s*)*"        # 项目符号 / 序号
        r"[*_【\[]{0,2}\s*"                    # Markdown 强调 / 方括号
        r"(?:建议|原因|解释)"
        r"\s*[*_】\]]{0,2}\s*[:：]"
    ),
)


def _has_structured_number_residue(text: str) -> bool:
    matches = list(_BRACKET_NUMBER_RE.finditer(text))
    numbers = {m.group(0).strip("[] \t") for m in matches}
    if "0" in numbers and "1" in numbers:
        return True
    return bool(matches and _NUMBER_CONTROL_ONLY_RE.match(text.strip()))


def _looks_like_review_comment(text: str) -> bool:
    return any(p.search(text) for p in _HIGH_CONFIDENCE_REVIEW_PATTERNS)


def _translation_text_failure_kind(text: str | None) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return "empty_translation"
    normalized = text.strip()
    if normalized == FAILED_TRANSLATION:
        return "quality_rejected"
    if "---" in normalized:
        return "quality_rejected"
    if _has_structured_number_residue(normalized):
        return "quality_rejected"
    if _looks_like_review_comment(normalized):
        return "quality_rejected"
    return None


def is_clean_translation_text(text: str | None) -> bool:
    """Return True only for subtitle text safe enough to write back."""
    return _translation_text_failure_kind(text) is None


def _failed_results_like(texts: list[str]) -> list[str]:
    return ["" if not t.strip() else FAILED_TRANSLATION for t in texts]


def _parse_numbered_batch_with_failure(
    raw: str, expected_count: int
) -> tuple[list[str] | None, str | None]:
    if expected_count == 0 and isinstance(raw, str) and not raw.strip():
        return [], None
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty_translation"
    if "---" in raw or _looks_like_review_comment(raw):
        return None, "quality_rejected"

    entries: dict[int, str] = {}
    current_idx: int | None = None
    current_lines: list[str] = []

    def flush_current() -> str | None:
        nonlocal current_idx, current_lines
        if current_idx is None:
            return None
        if current_idx in entries:
            return "numbering_format"
        text = "\n".join(current_lines).strip()
        failure_kind = _translation_text_failure_kind(text)
        if failure_kind is not None:
            return failure_kind
        entries[current_idx] = text
        return None

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _NUMBERED_TRANSLATION_RE.match(line)
        if m:
            failure_kind = flush_current()
            if failure_kind is not None:
                return None, failure_kind
            next_idx = int(m.group(1))
            if not 0 <= next_idx < expected_count:
                return None, "numbering_format"
            current_idx = next_idx
            current_lines = [m.group(2).strip()]
            continue
        if current_idx is None:
            return None, "numbering_format"
        current_lines.append(line)

    failure_kind = flush_current()
    if failure_kind is not None:
        return None, failure_kind
    if set(entries) != set(range(expected_count)):
        return None, "numbering_format"
    return [entries[i] for i in range(expected_count)], None


def _parse_name_batch(raw: str, expected_count: int):
    """解析翻译专用对象，字幕与附加名称资料分别核验。"""
    if not isinstance(raw, str) or not raw.strip():
        return None, [], [], [], "empty_translation"
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None, [], [], [], "numbering_format"
    if not isinstance(data, dict) or not isinstance(data.get("subtitles"), list):
        return None, [], [], [], "numbering_format"
    parts = {}
    for row in data["subtitles"]:
        if not isinstance(row, dict):
            return None, [], [], [], "numbering_format"
        index, value = row.get("index"), row.get("text")
        if type(index) is not int or not 0 <= index < expected_count or index in parts:
            return None, [], [], [], "numbering_format"
        parts[index] = value
    if set(parts) != set(range(expected_count)):
        return None, [], [], [], "numbering_format"

    # 编号完整后再逐条验内容，坏句留在原位，不丢弃其他合格译文。
    for index, value in parts.items():
        failure_kind = _translation_text_failure_kind(value)
        if not isinstance(value, str):
            failure_kind = "numbering_format"
        elif (re.search(r"(?m)^\s*(?:#{1,3}\s*)?(?:术语表|名称表|人名表)\s*[:：]?\s*$", value)
              or re.search(r"(?m)^\s*(?:#{1,3}\s*)?(?:术语表|名称表|人名表)\s*[:：][^\n]*(?:→|->)", value)):
            failure_kind = "numbering_format"
        if failure_kind:
            if expected_count == 1:
                return None, [], [], [], failure_kind
            parts[index] = FAILED_TRANSLATION
        else:
            parts[index] = value.strip()

    terms = []
    if isinstance(data.get("terms"), list):
        for row in data["terms"]:
            if not isinstance(row, dict):
                continue
            source, target, kind = row.get("source"), row.get("target"), row.get("kind")
            if (isinstance(source, str) and source.strip() and isinstance(target, str)
                    and target.strip() and isinstance(kind, str)
                    and kind in {"person", "other", "unknown"}):
                terms.append({"source": source.strip(), "target": target.strip(), "kind": kind})
    observations = []
    if isinstance(data.get("observations"), list):
        for row in data["observations"]:
            if not isinstance(row, dict):
                continue
            index, source, used, kind = (row.get("index"), row.get("source"),
                                         row.get("used"), row.get("kind"))
            if (type(index) is int and 0 <= index < expected_count
                    and isinstance(source, str) and source.strip()
                    and isinstance(used, str) and used.strip()
                    and isinstance(kind, str) and kind in {"person", "other", "unknown"}):
                observations.append({"index": index, "source": source.strip(),
                                     "used": used.strip(), "kind": kind})
    unresolved = data.get("unresolved_names")
    unresolved = [v.strip() for v in unresolved if isinstance(v, str) and v.strip()] if isinstance(unresolved, list) else []
    return [parts[i] for i in range(expected_count)], terms, observations, unresolved, None


def _is_chinese_target(target_lang: str) -> bool:
    normalized = (target_lang or "").strip().lower()
    return normalized.startswith("zh") or "中文" in normalized or normalized in {
        "chinese",
        "简体",
        "繁体",
    }


def _is_unchanged_pure_proper_name(source: str, translated: str) -> bool:
    normalized_source = source.strip()
    words = re.findall(r"[A-Za-z]+", normalized_source.casefold())
    return (
        normalized_source == translated.strip()
        and bool(_PURE_PROPER_NAME_RE.fullmatch(normalized_source))
        and not any(word in _COMMON_SUBTITLE_NON_NAME_WORDS for word in words)
    )


def _is_recorded_unchanged_name(source, translated, name_state, candidates=(), observations=(), index=None):
    """只允许整句等于首次原文写法的人名；候选尚不修改持久表。"""
    if name_state is None or source.strip() != translated.strip():
        return False
    name = source.strip()
    if not name:
        return False
    rows = [*name_state.get("terms", []), *candidates]
    first = next((row for row in rows if row.get("source", "").strip().casefold() == name.casefold()), None)
    if not first or first.get("target", "").strip() != name:
        return False
    current_candidate = any(
        row.get("kind") == "person"
        and row.get("source", "").strip() == name
        for row in candidates
    )
    return current_candidate or any(
        row.get("index") == index and row.get("kind") == "person"
        and row.get("source", "").strip() == name and row.get("used", "").strip() == name
        for row in observations
    )


def _batch_target_language_failure_kind(
    source_texts: list[str], translated_parts: list[str], target_lang: str,
    *, name_state=None, candidates=(), observations=(),
) -> str | None:
    """Reject a non-Chinese batch while allowing unchanged proper-name-only lines."""
    if not _is_chinese_target(target_lang):
        return None

    target_language_parts: list[str] = []
    for index, (source, translated) in enumerate(zip(source_texts, translated_parts)):
        if (_is_unchanged_pure_proper_name(source, translated)
                or _is_unchanged_marked_english(source, translated)
                or _is_recorded_unchanged_name(source, translated, name_state,
                                               candidates, observations, index)):
            continue
        if source.strip() == translated.strip():
            return "quality_rejected"
        target_language_parts.append(translated)

    if not target_language_parts:
        return None
    combined = "".join(target_language_parts)
    cjk_count = sum(1 for char in combined if "\u4e00" <= char <= "\u9fff")
    if cjk_count / max(len(combined), 1) < 0.1:
        return "quality_rejected"
    return None


def _debug_summary(value: str | None) -> str:
    if not value:
        return "(空)"
    return str(value)[:300]


def classify_translation_failure(
    error: BaseException | None = None, *, empty_translation: bool = False
) -> str:
    """Map transport/service failures to a small, stable public contract."""
    if empty_translation:
        return "empty_translation"

    response = getattr(error, "response", None)
    raw_statuses = (
        getattr(error, "code", None),
        getattr(error, "status", None),
        getattr(error, "status_code", None),
        getattr(response, "status_code", None),
    )
    status = None
    for raw_status in raw_statuses:
        try:
            status = int(raw_status)
            break
        except (TypeError, ValueError):
            continue

    if status in (401, 403):
        return "auth"
    if status == 429 and "insufficient_quota" in _error_body_text(error):
        # ⑦.5 R5：OpenAI 额度用完也回 429，但这是没钱了，不是「太忙」。
        return "insufficient_balance"
    if status == 402:
        # D-1 增 1：余额不足要单独告诉用户（充值后会自动继续），不能混进服务器出错。
        return "insufficient_balance"
    if status == 429:
        return "rate_limit"
    if status is not None and 500 <= status <= 599:
        return "service_error"
    if status is not None and 400 <= status <= 499:
        # D-1 增 3：400 / 404 / 413 这类不会自己好，原地等只会永远等下去。
        return "request_rejected"
    if status is not None:
        return "unknown"

    reason = getattr(error, "reason", None)
    if isinstance(error, (TimeoutError, socket.timeout)) or isinstance(
        reason, (TimeoutError, socket.timeout)
    ):
        return "timeout"
    if isinstance(error, ssl.SSLError) or isinstance(reason, ssl.SSLError):
        return "connection"
    if isinstance(error, (ConnectionError, urllib.error.URLError)) or isinstance(
        reason, ConnectionError
    ):
        return "connection"
    # IncompleteRead / BadStatusLine 只挂在 HTTPException 下，不是 ConnectionError，
    # 会被漏成 unknown 而躲过熔断——可连接其实已经断流了。
    # RemoteDisconnected 因为同时继承 ConnectionResetError，上面那条就能认出。
    if isinstance(error, (IncompleteRead, BadStatusLine)) or isinstance(
        reason, (IncompleteRead, BadStatusLine)
    ):
        return "connection"

    message = str(error or "").lower()
    if "rate limit" in message or "too many requests" in message:
        return "rate_limit"
    if any(marker in message for marker in ("unauthorized", "forbidden", "authentication")):
        return "auth"
    if "timeout" in message or "timed out" in message:
        return "timeout"
    if any(
        marker in message
        for marker in ("service unavailable", "bad gateway", "internal server error")
    ):
        return "service_error"
    if any(
        marker in message
        for marker in ("connection", "network", "name resolution", "ssl", "certificate")
    ):
        return "connection"
    return "unknown"


def _error_body_text(error) -> str:
    """HTTP 错误回复的正文（只读一次，缓存在异常对象上）。"""
    cached = getattr(error, "_d1_body_text", None)
    if cached is not None:
        return cached
    text = ""
    try:
        reader = getattr(error, "read", None)
        raw = reader() if callable(reader) else b""
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw or "")
    except Exception:
        text = ""
    try:
        error._d1_body_text = text
    except Exception:
        pass
    return text


def retry_after_seconds(error: BaseException | None) -> int | None:
    """平台在 Retry-After 头里给的秒数；没有或不是秒数就返回 None。"""
    headers = getattr(error, "headers", None)
    if headers is None:
        headers = getattr(getattr(error, "response", None), "headers", None)
    try:
        value = headers.get("Retry-After") if headers is not None else None
        seconds = int(str(value).strip()) if value is not None else None
    except (TypeError, ValueError, AttributeError):
        return None
    return seconds if seconds is not None and seconds >= 0 else None


def _log_unknown_failure(tlog, name: str, error: BaseException, kind: str) -> None:
    # D-1 增 4：认不出的错会让付费任务停在出错，用户要能从日志里找到根因。
    if kind == "unknown":
        tlog.error("LLM 请求出现无法识别的错误 (%s): %r", name, error, exc_info=error)


@dataclass
class TranslationResult:
    translated: list[str]       # Same length as input, failed items = "[翻译失败]"
    backend_name: str           # Which backend produced this result
    tokens_used: dict | None = None  # {input_tokens, output_tokens, model} for LLM
    duration_ms: int = 0
    failure_kind: str | None = None
    # D-1 增 2：底层把异常收成 failure_kind 时，平台给的 Retry-After 一并带出来。
    retry_after: int | None = None
    name_terms: list[dict] = field(default_factory=list)
    name_observations: list[dict] = field(default_factory=list)
    unresolved_names: list[str] = field(default_factory=list)


class TranslationBackend(ABC):
    @abstractmethod
    def translate_batch(self, texts: list[str], source_lang: str = "auto",
                        target_lang: str = "zh", context: str = "") -> TranslationResult:
        """Translate a list of texts. context is optional LLM context summary."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable backend name."""
        ...

    @property
    def max_chars_per_batch(self) -> int:
        return 2000

    @property
    def requires_api_key(self) -> bool:
        return False

    @property
    def is_llm(self) -> bool:
        return False

    @property
    def enabled(self) -> bool:
        """Whether this backend is functional. Set False for stubs."""
        return True


class LLMBackend(TranslationBackend):
    """LLM 后端基类。

    子类只需重写三个东西：_api_url, _build_headers(), _call_api_parse()。
    translate_raw / translate_batch 由基类统一提供，零重复代码。

    加一个新平台（如 Kimi）只需 ~25 行。
    """

    platform = "custom"

    @property
    def is_llm(self) -> bool:
        return True

    @property
    def requires_api_key(self) -> bool:
        return True

    @property
    def max_input_tokens(self) -> int:
        """从当前接入的型号资料中取输入上限，缺资料按 32768 估算。"""
        from backend.model_cache import get_model_context
        return get_model_context(getattr(self, "_model", ""), self.platform)

    # ── 子类必须重写 ──────────────────────────────────────

    @property
    def _api_url(self) -> str:
        raise NotImplementedError

    def _build_headers(self) -> dict:
        raise NotImplementedError

    def _call_api_parse(self, response_data: dict) -> str:
        """从 API response JSON 中提取文本内容。各平台 JSON 结构不同。"""
        raise NotImplementedError

    # ── 子类可选重写 ──────────────────────────────────────

    def _request_body_options(self, max_tokens: int) -> dict:
        """返回当前平台需要补进请求体的参数；默认不添加任何内容。

        DeepSeek 用它关掉「思考模式」——新模型默认会先想一段再回答，翻字幕
        用不上，只是更慢更贵。默认返回空字典，对其余平台完全无影响。
        """
        return {}

    def _build_body(self, prompt: str, max_tokens: int) -> bytes:
        """构建请求体。默认 OpenAI 兼容格式。Claude / Gemini 等需重写。"""
        import json as _json
        body = {
            "model": getattr(self, "_model", "default"),
            "max_tokens": max_tokens,
            "temperature": 0.3,
            "messages": [{"role": "user", "content": prompt}],
        }
        body.update(self._request_body_options(max_tokens))
        return _json.dumps(body).encode()

    def _call_api_raw(self, prompt: str, max_tokens: int = 8192) -> tuple:
        """Like _call_api but returns (parsed_text, raw_response_json_dict)."""
        import json as _json, urllib.request as _urllib
        body = self._build_body(prompt, max_tokens)
        req = _urllib.Request(
            self._api_url, data=body, headers=self._build_headers()
        )
        with _urllib.urlopen(req, timeout=120) as resp:
            data = _json.loads(resp.read().decode())
            return self._parse_reply(data), data

    def _parse_reply(self, data: dict) -> str:
        """⑦.5 R2：平台回了 200 但答复里缺正文（Gemini 安全拦截、Claude 空 content）
        → 当作空答复（AI 回答有问题），不当成认不出的程序错误。"""
        import logging
        try:
            return self._call_api_parse(data)
        except (KeyError, IndexError, TypeError) as error:
            logging.getLogger("backend.translation").warning(
                "平台回了成功但答复缺正文 (%s): %r", self.name, error)
            return ""

    def _call_api(self, prompt: str, max_tokens: int = 8192) -> str:
        """发送 prompt 到 LLM API，返回原始文本。子类通常不需要重写。"""
        text, _ = self._call_api_raw(prompt, max_tokens)
        return text

    def _extract_tokens(self, response_data: dict) -> dict | None:
        """Extract token usage from API response. Override for non-OpenAI formats."""
        if response_data is None:
            return None
        usage = response_data.get("usage")
        if usage:
            return {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            }
        return None

    # ── 基类统一提供（子类不需要动）──────────────────────

    def translate_raw(self, prompt: str, max_tokens: int = 8192) -> TranslationResult:
        """直接发送 prompt，返回原始文本。不做任何切分。"""
        import time as _time, logging
        _tlog = logging.getLogger("backend.translation")
        t0 = _time.monotonic()
        try:
            content, raw_data = self._call_api_raw(prompt, max_tokens)
            dur_ms = int((_time.monotonic() - t0) * 1000)
            # 必须先判类型再取长度。`if content` 只挡得住 None/""，
            # 真值非字符串（123、True、object()）会在 len() 上抛 TypeError，
            # 被外层 except 归成 unknown —— 那就绕过了「连续两次空返回就停手」。
            content_len = len(content) if isinstance(content, str) else 0
            failure_kind = (
                "empty_translation"
                if not isinstance(content, str) or not content.strip()
                else None
            )
            _tlog.debug(
                "LLM translate_raw 完成 (%s): 类别=%s, %dms, 返回%d字, "
                "内容前300字: %s",
                self.name,
                failure_kind or "success",
                dur_ms,
                content_len,
                _debug_summary(content),
            )
            return TranslationResult(
                # `translated` 的契约是 list[str]。接口交回非字符串（None 等）时
                # 上面已判成 empty_translation，这里必须规范成空串再交出去——
                # 否则下游任何一个 .strip() 都会把整个翻译任务打崩。
                translated=[content if isinstance(content, str) else ""],
                backend_name=self.name,
                tokens_used=self._extract_tokens(raw_data),
                duration_ms=dur_ms,
                failure_kind=failure_kind,
            )
        except Exception as error:
            dur_ms = int((_time.monotonic() - t0) * 1000)
            failure_kind = classify_translation_failure(error)
            _tlog.debug(
                "LLM translate_raw 完成 (%s): 类别=%s, %dms",
                self.name,
                failure_kind,
                dur_ms,
            )
            _log_unknown_failure(_tlog, self.name, error, failure_kind)
            return TranslationResult(
                translated=[""],
                backend_name=self.name,
                duration_ms=dur_ms,
                failure_kind=failure_kind,
                retry_after=retry_after_seconds(error),
            )

    def translate_raw_json(self, prompt: str, system_prompt: str = None) -> str:
        """发送 prompt + system_prompt，开启 JSON mode，返回 LLM 原始文本。

        独立构建 request body（不经过 _build_body），直接发 HTTP 请求。
        返回原始字符串供 json.loads() 解析。
        """
        import json as _json, urllib.request as _urllib, logging
        _tlog = logging.getLogger("backend.translation")
        t0 = __import__('time').monotonic()

        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})

        body_data = {
            "model": self._model,
            "messages": msgs,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        body_data.update(self._request_body_options(8192))
        body = _json.dumps(body_data).encode()

        try:
            req = _urllib.Request(self._api_url, data=body, headers=self._build_headers())
            with _urllib.urlopen(req, timeout=120) as resp:
                data = _json.loads(resp.read().decode())
            raw = data["choices"][0]["message"]["content"]
            dur_ms = int((__import__('time').monotonic() - t0) * 1000)
            _tlog.debug("LLM translate_raw_json 成功 (%s): %dms, 返回%d字",
                        self.name, dur_ms, len(raw) if raw else 0)
            return raw
        except Exception as e:
            dur_ms = int((__import__('time').monotonic() - t0) * 1000)
            _tlog.warning("LLM translate_raw_json 失败 (%s): %s (耗时 %dms)",
                          self.name, e, dur_ms)
            raise

    def translate_batch(self, texts: list[str], source_lang: str = "auto",
                        target_lang: str = "zh", context: str = "", *,
                        name_state: dict | None = None) -> TranslationResult:
        """拼接 texts → 一次 LLM 调用 → 按编号切分回填。所有 LLM 统一。"""
        import time as _time, logging
        _tlog = logging.getLogger("backend.translation")
        t0 = _time.monotonic()

        non_empty = [(i, t.strip()) for i, t in enumerate(texts) if t.strip()]
        results = _failed_results_like(texts)

        if not non_empty:
            return TranslationResult(
                translated=results, backend_name=self.name, duration_ms=0
            )

        ctx_prefix = f"语境: {context}\n\n" if context else ""
        joined = "\n".join(f"[{i}] {t}" for i, (_, t) in enumerate(non_empty))
        prompt = (
            f"{ctx_prefix}"
            f"你是专业视频字幕翻译。将以下字幕逐段翻译成{target_lang}。\n"
            f"{SHARED_TRANSLATION_RULES}\n"
            f"{LAYOUT_FRIENDLY_RULES}\n"
            f"仅按 [编号] 译文 格式输出。除编号和译文外，"
            f"不要输出解释、分隔符或 Markdown。\n"
            # P404：条数对不上是整批作废的头号原因，模型最爱把相邻两条并成一条。
            f"必须返回和输入完全相同的条数，不许合并、不许拆分，"
            f"哪怕两条本来是一句话。\n\n"
            f"{joined}"
        )

        if name_state is not None:
            prompt = (
                f"{ctx_prefix}你是专业视频字幕翻译。将以下字幕逐条翻译成{target_lang}。\n"
                f"{SHARED_TRANSLATION_RULES}\n{LAYOUT_FRIENDLY_RULES}\n"
                "上面‘只输出单行译文本身’只约束每条字幕的 text 字段，整个回复必须按下述 JSON 格式输出。\n"
                "同一名称优先按参考中首次确定的写法；本批新名称同一回复内也统一。"
                "姓名拿不准时可以保留原文，品牌店名按原有规则处理。\n"
                "只输出一个完整 JSON 对象，不加解释："
                "subtitles 为按本次从 0 开始编号的 {index,text} 列表；"
                "terms 为本批名称的 {source,target,kind} 列表，kind 是 person、other 或 unknown；"
                "observations 为实际字幕中用到的 {index,source,used,kind} 列表；"
                "unresolved_names 为发现但无法确定写法的人名原文列表。"
                "每句字幕恰有一项，不得合并、拆分或在字幕中附表。\n\n"
                f"{joined}"
            )

        raw = None
        raw_data = None
        failure_kind = None
        retry_after = None
        name_terms, name_observations, unresolved_names = [], [], []
        try:
            raw, raw_data = self._call_api_raw(prompt, max_tokens=4096)
            if name_state is None:
                parts, failure_kind = _parse_numbered_batch_with_failure(raw, len(non_empty))
            else:
                parts, name_terms, name_observations, unresolved_names, failure_kind = _parse_name_batch(
                    raw, len(non_empty)
                )
            if parts is not None:
                if name_state is None or len(non_empty) == 1:
                    failure_kind = _batch_target_language_failure_kind(
                        [text for _, text in non_empty], parts, target_lang,
                        name_state=name_state, candidates=name_terms, observations=name_observations,
                    )
                elif _is_chinese_target(target_lang):
                    # 已有的原文未译检查逐条执行；其余逐条质量检查由编排层执行。
                    for index, ((_, source), part) in enumerate(zip(non_empty, parts)):
                        if (source.strip() == part.strip()
                                and not _is_unchanged_pure_proper_name(source, part)
                                and not _is_unchanged_marked_english(source, part)
                                and not _is_recorded_unchanged_name(
                                    source, part, name_state, name_terms, name_observations, index)):
                            parts[index] = FAILED_TRANSLATION
                if failure_kind is None:
                    for target_idx, part in enumerate(parts):
                        original_idx = non_empty[target_idx][0]
                        results[original_idx] = part
        except Exception as error:
            failure_kind = classify_translation_failure(error)
            retry_after = retry_after_seconds(error)
            _log_unknown_failure(_tlog, self.name, error, failure_kind)

        _tlog.debug(
            "LLM translate_batch 完成 (%s): 类别=%s, %dms, 原始返回前300字: %s",
            self.name,
            failure_kind or "success",
            int((_time.monotonic() - t0) * 1000),
            _debug_summary(raw),
        )

        return TranslationResult(
            translated=results,
            backend_name=self.name,
            tokens_used=self._extract_tokens(raw_data) if raw_data else None,
            duration_ms=int((_time.monotonic() - t0) * 1000),
            failure_kind=failure_kind,
            retry_after=retry_after,
            name_terms=name_terms,
            name_observations=name_observations,
            unresolved_names=unresolved_names,
        )
