import re


MAX_CHUNK_CHARS = 240
QUOTE_MARKS = re.compile(r'["“”‘’«»「」『』]')


def clean_for_tts(text: str) -> str:
    """Remove quote marks that should not be spoken by a TTS engine."""
    return QUOTE_MARKS.sub("", text)


def chunk_sentences(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split text into natural chunks while preserving punctuation."""
    text = clean_for_tts(text).strip()
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?。！？])\s*|\n+", text)
        if part.strip()
    ]
    chunks: list[str] = []
    for sentence in sentences:
        while len(sentence) > max_chars:
            split_at = sentence.rfind(" ", 0, max_chars)
            split_at = split_at if split_at > 0 else max_chars
            chunks.append(sentence[:split_at].strip())
            sentence = sentence[split_at:].strip()
        if sentence:
            chunks.append(sentence)
    return chunks or [text.strip()]
