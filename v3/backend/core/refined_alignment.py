"""原词 ↔ 润色文的词流和字流对齐。**全项目只此一份。**

这些调用都只读润色文，保留原词和原词时间：
  · 润色后并组（A+ §13）：组尾词原词带句号、润色文里对应的词没有 → 这一刀切在假句号上。
  · 排版改动 3 / §15.1：排版要知道润色删掉了哪些句号、在哪里是句末。
  · P572：找出原文里的停顿和 AI 报词所对应的真实原词边界。

规则（来自方案与实验 `faithful.only_remove`、`r1_align.prepare`）：去标点、转小写后
用 difflib 按顺序对齐；整组相似度 < 0.6 视为对不齐；只认一一对应的词或字
（相等块，或长度相等的替换块）。
"""

import difflib
import re
import unicodedata

MIN_ALIGN_RATIO = 0.6

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
KANA = re.compile(r"[ぁ-ゖ゙-ゟァ-ヺー-ヿｦ-ﾟ]")
HANGUL = re.compile(r"[ᄀ-ᇿㄱ-ㆎ가-힣]")
_UNSPACED = re.compile(HAN.pattern + "|" + KANA.pattern)
_PAUSE_MARK = re.compile(r"⏸\d+(?:\.\d+)?秒|⏸")
_SOURCE_CHUNK = re.compile(r"[^\s—–-]+")
_LEGACY_EN_PUNCT = re.compile(r"[^a-z0-9']")


def has_unspaced_script(text: str) -> bool:
    return bool(_UNSPACED.search(text or ""))


def _latin_alnum(ch: str) -> bool:
    return ch.isdecimal() or unicodedata.name(ch, "").startswith("LATIN ")


def source_token_spans(text: str, *, characters=False, legacy_english=False) -> list[tuple[str, int]]:
    """词或字与它在原文中的起点。词模式保留英文的空格、破折号和撇号口径。"""
    if legacy_english:
        # 英文提示词的停顿位置也必须与旧版本完全一致，包括名字里出现的非 ASCII 字符。
        return [(token, m.start()) for m in _SOURCE_CHUNK.finditer(text or "")
                if (token := _LEGACY_EN_PUNCT.sub("", m[0].lower().replace("’", "'")))]
    text = _PAUSE_MARK.sub(lambda m: " " * len(m[0]), text or "")
    result = []
    for match in _SOURCE_CHUNK.finditer(text):
        chunk = []
        for pos, ch in enumerate(match[0], match.start()):
            if ch.isalnum():
                chunk.append((ch.lower(), pos))
            elif ch in "'’" and (not characters or (
                    match.start() < pos < match.end() - 1
                    and _latin_alnum(text[pos - 1]) and _latin_alnum(text[pos + 1]))):
                chunk.append(("'", pos))
            elif chunk and unicodedata.combining(ch) and (
                    text[pos - 1].isalpha() or unicodedata.combining(text[pos - 1])):
                base, start = chunk[-1]
                chunk[-1] = (unicodedata.normalize("NFC", base + ch), start)
        if characters:
            result.extend(chunk)
        elif chunk:
            result.append(("".join(token for token, _ in chunk), match.start()))
    return result


def owned_source_tokens(texts, *, characters=False, legacy_english=False):
    """把原词切成用于匹配的小单位，每个单位记住自己的原词索引。"""
    tokens, owners = [], []
    for k, text in enumerate(texts):
        for token, _ in source_token_spans(text, characters=characters, legacy_english=legacy_english):
            tokens.append(token)
            owners.append(k)
    return tokens, owners


def _norm(token: str) -> str:
    return re.sub(r"[^\w']", "", str(token)).lower()


def align_opcodes(raw_tokens, refined_tokens):
    """逐词对齐的操作列表（difflib opcodes）；整组相似度 < 0.6 返回 ``None``（对不齐，一个词也不认）。"""
    if not raw_tokens or not refined_tokens:
        return None
    matcher = difflib.SequenceMatcher(
        a=[_norm(t) for t in raw_tokens], b=[_norm(t) for t in refined_tokens], autojunk=False)
    if matcher.ratio() < MIN_ALIGN_RATIO:
        return None
    return matcher.get_opcodes()


def korean_words_joined(text, raw, refined, opcodes) -> bool:
    """Qwen 韩文有时连写。仅在词流未对齐或发现连写时，允许用字找原词边界。"""
    return bool(HANGUL.search(text or "")) and (opcodes is None or any(
        tag == "replace" and i2 - i1 > j2 - j1
        and "".join(raw[i1:i2]) == "".join(refined[j1:j2])
        for tag, i1, i2, j1, j2 in opcodes))


def aligned_token_indices(opcodes):
    """原文索引到润色文索引，只认相等块或等长替换块。"""
    for tag, i1, i2, j1, j2 in opcodes or ():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            yield from zip(range(i1, i2), range(j1, j2))


def numbered_word_boundaries(word_texts, refined_text: str, *, eligible_ids=None) -> tuple[str, set[int]]:
    """把可切的相邻原词缝标在润色文上，编号就是右侧原词的下标。"""
    raw, owners = owned_source_tokens(word_texts, characters=True)
    spans = source_token_spans(refined_text, characters=True)
    opcodes = align_opcodes(raw, [token for token, _ in spans])
    starts, ends = {}, {}
    for tag, i1, i2, j1, j2 in opcodes or ():
        if tag not in ("equal", "replace"):
            continue
        starts[i1], ends[i2] = j1, j2
        # 不等长的替换（如 おさだ → 尾崎）只能确定整块的起止。
        if i2 - i1 == j2 - j1:
            for i in range(i1 + 1, i2):
                starts[i] = ends[i] = j1 + i - i1

    marks = {}
    for i, j in starts.items():
        # 同时对得上左端和右端，才能避开润色新增或删掉文字形成的假词缝。
        if ends.get(i) != j or owners[i] != owners[i - 1] + 1:
            continue
        k = owners[i]
        if eligible_ids is None or k in eligible_ids:
            marks[spans[j][1]] = k
    for pos, k in sorted(marks.items(), reverse=True):
        refined_text = refined_text[:pos] + f"【{k}】" + refined_text[pos:]
    return refined_text, set(marks.values())


def one_to_one_refined_tokens(raw_tokens, refined_text) -> list:
    """返回与 ``raw_tokens`` 等长的列表：每个原词一一对应的润色词，对不上的是 ``None``。"""
    refined = str(refined_text or "").split()
    result = [None] * len(raw_tokens)
    for i, j in aligned_token_indices(align_opcodes(raw_tokens, refined)):
        result[i] = refined[j]
    return result
