"""Hide API keys in user-visible logs."""
import re

# Regex patterns for log scrubbing
KEY_PATTERNS = [
    re.compile(r'sk-[a-zA-Z0-9_-]{20,}'),
    re.compile(r'ai-[a-zA-Z0-9_-]{20,}'),
    re.compile(r'AIza[a-zA-Z0-9_-]{30,}'),
    re.compile(r'sk-[a-zA-Z0-9]{20,}'),
]


def scrub_logs(text: str) -> str:
    """Replace API key patterns with [REDACTED]."""
    for pattern in KEY_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text
