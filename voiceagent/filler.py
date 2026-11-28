from __future__ import annotations

import random

from voiceagent.audio.wav import wav_duration

# None of these may contain medical information. Kept to six words or fewer: the answer waits for
# the filler to finish playing, so a long line delays it (E4: 12-word generated lines cost ~5 s).
FILLER_LINES = [
    "One moment, let me check.",
    "Let me look that up.",
    "Okay, give me a second.",
    "Let me check on that.",
    "One moment please.",
    "Good question. Give me a moment.",
    "Okay, let me dig into that.",
    "I'm looking that up now.",
    "Just a moment.",
    "Let me double check that.",
    "Bear with me a second.",
    "Let me find that for you.",
]


def word_count(text: str) -> int:
    return len(text.split())


def clean_generated(text: str) -> str:
    """The router writes 'EXPERT: <sentence>'; drop the separator left after the token."""
    return text.strip().lstrip(":-").strip()


class FillerBank:
    """Holding lines rendered once at startup, so playing one costs no TTS time per turn."""

    def __init__(self, lines: list[str] = FILLER_LINES, seed: int = 0, max_words: int | None = None):
        self.lines = [x for x in lines if max_words is None or word_count(x) <= max_words] or lines
        self.durations: dict[str, float] = {}
        self.rng = random.Random(seed)

    async def prerender(self, tts) -> None:
        for line in self.lines:
            wav, _ = await tts.synthesize(line)
            self.durations[line] = wav_duration(wav)

    def pick(self) -> tuple[str, float]:
        line = self.rng.choice(self.lines)
        return line, self.durations[line]
