#!/usr/bin/env python3
"""
Build three Kokoro-synthesized demo WAVs from a NanoGPT/voice-agent JSONL turn log.

One turn is selected for each llm_model: small, large, and turbo.
The script does not modify the JSONL or any agent source files.

Install (in the environment where Kokoro is available):
    pip install kokoro soundfile numpy

Example:
    python build_demo_wavs.py adaptive_n32.jsonl --out-dir demo_wavs

Optional:
    python build_demo_wavs.py adaptive_n32.jsonl \
        --out-dir demo_wavs --voice af_heart --lang a

The WAVs are re-synthesized with Kokoro. They are not the original captured audio.
Logged timing is used for the initial silence and filler-to-answer placement.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from kokoro import KPipeline


MODELS = ("small", "large", "turbo")
SAMPLE_RATE = 24000


def load_turns(path: Path) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"Skipping malformed JSON on line {line_number}: {exc}")
                continue

            row["_jsonl_line"] = line_number
            turns.append(row)
    return turns


def choose_turn(turns: list[dict[str, Any]], model: str) -> dict[str, Any]:
    """Choose the first successful, non-empty answer for the requested model."""
    candidates = [
        row for row in turns
        if str(row.get("llm_model", "")).lower() == model
        and isinstance(row.get("answer"), str)
        and row["answer"].strip()
        and not row.get("error")
    ]
    if not candidates:
        raise RuntimeError(
            f"No usable turn found for llm_model={model!r}. "
            "Check that the JSONL contains this model and a non-empty answer."
        )
    return candidates[0]


def clean_for_speech(text: str) -> str:
    # Remove leading punctuation that can occur at the start of streamed answers.
    return re.sub(r"^[\s:;,.!?—-]+", "", text).strip()


def synthesize(
    pipeline: KPipeline,
    text: str,
    voice: str,
    speed: float,
) -> np.ndarray:
    """Synthesize text and concatenate Kokoro's emitted audio chunks."""
    text = clean_for_speech(text)
    if not text:
        return np.zeros(0, dtype=np.float32)

    chunks: list[np.ndarray] = []
    for _graphemes, _phonemes, audio in pipeline(
        text, voice=voice, speed=speed
    ):
        if audio is None:
            continue
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()

