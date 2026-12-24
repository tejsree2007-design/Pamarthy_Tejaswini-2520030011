import re


def text_metrics(text):
    words = re.findall(r"\b[\w'-]+\b", text.lower())
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    unique_ratio = len(set(words)) / len(words) if words else 0.0
    repeated_ratio = (len(lines) - len(set(lines))) / len(lines) if lines else 0.0
    return {
        "word_count": len(words),
        "lexical_diversity": round(unique_ratio, 4),
        "repeated_line_ratio": round(repeated_ratio, 4),
        "empty_output": not bool(text.strip()),
    }


def seconds_from_ns(value):
    try:
        return round(float(value) / 1_000_000_000, 4)
    except (TypeError, ValueError):
        return ""


def tokens_per_second(tokens, duration_ns):
    try:
        duration = float(duration_ns) / 1_000_000_000
        return round(int(tokens) / duration, 3) if duration > 0 else ""
    except (TypeError, ValueError):
        return ""
