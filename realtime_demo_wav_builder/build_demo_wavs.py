#!/usr/bin/env python3
"""
Build three Kokoro-synthesized demo WAVs from a NanoGPT/voice-agent JSONL turn log.

One turn is used for each llm_model: small, large, and turbo.
Each demo WAV contains: the spoken question, the logged delay, the filler (large and
turbo only) and the answer.

Voices
    questions: small -> am_echo, large -> am_adam, turbo -> am_michael
    filler + answers (all models): af_heart

The script does not modify the JSONL or any agent source files.

Install (in the environment where Kokoro is available):
    pip install kokoro soundfile numpy
    # plus the system package espeak-ng (apt install espeak-ng / brew install espeak-ng)

Example:
    python build_demo_wavs.py adaptive_n32-run-62295997.jsonl --out-dir demo_wavs

Pick different turns by JSONL line number (small,large,turbo):
    python build_demo_wavs.py adaptive_n32-run-62295997.jsonl --lines 1,17,121

Use `--lines auto,auto,auto` to let the script choose the first clean turn per model.

The WAVs are re-synthesized with Kokoro. They are not the original captured audio.
Logged timing is used for the delay between the end of the question and the first
agent audio (t_first_audio - t_start, i.e. the logged ttfa), and for the
filler-to-answer placement.
"""

from __future__ import annotations

import argparse
import json
import re
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from kokoro import KPipeline


MODELS = ("small", "large", "turbo")
ROUTE_FOR_MODEL = {
    "small": "answer",
    "large": "escalate_large",
    "turbo": "escalate_turbo",
}

# Voice that speaks the question for each model's demo (small, large, turbo).
DEFAULT_QUESTION_VOICES = ("am_echo", "am_adam", "am_michael")
# Voice that speaks the filler and the answer in every demo.
DEFAULT_ANSWER_VOICE = "af_heart"

# JSONL line numbers of the turns used for small, large, turbo.
#   1   small : "What are the genetic changes related to fumarase deficiency?"
#   89  large : "What are the genetic changes related to distal myopathy 2?"
#   78  turbo : "What is Polyarteritis nodosa?"
DEFAULT_LINES = ("1", "89", "78")

SAMPLE_RATE = 24000
LEAD_IN_S = 0.4  # short silence before the question starts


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


def clean_for_speech(text: str) -> str:
    # Remove leading punctuation that can occur at the start of streamed answers
    # (e.g. ": The genetic change..." or ". Congenital...").
    return re.sub(r"^[\s:;,.!?\u2014-]+", "", text).strip()


def is_usable(row: dict[str, Any], model: str) -> bool:
    return (
        str(row.get("llm_model", "")).lower() == model
        and row.get("route") == ROUTE_FOR_MODEL[model]
        and isinstance(row.get("answer"), str)
        and bool(row["answer"].strip())
        and not row.get("error")
        and row.get("t_first_audio") is not None
        and row.get("t_start") is not None
    )


def choose_turn(
    turns: list[dict[str, Any]], model: str, line: str = "auto"
) -> dict[str, Any]:
    """Return the turn for `model`.

    `line` is either a JSONL line number or "auto". Auto picks the first clean turn
    with a 60-300 character answer, falling back to the shortest answer.
    """
    if line != "auto":
        wanted = int(line)
        for row in turns:
            if row["_jsonl_line"] == wanted:
                if not is_usable(row, model):
                    raise RuntimeError(
                        f"JSONL line {wanted} is not a usable {model!r} turn "
                        f"(llm_model={row.get('llm_model')!r}, route={row.get('route')!r})."
                    )
                return row
        raise RuntimeError(f"JSONL line {wanted} not found in the input file.")

    candidates = [row for row in turns if is_usable(row, model)]
    if not candidates:
        raise RuntimeError(
            f"No usable turn found for llm_model={model!r}, "
            f"route={ROUTE_FOR_MODEL[model]!r}."
        )
    good = [r for r in candidates if 60 <= len(clean_for_speech(r["answer"])) <= 300]
    if good:
        return good[0]
    return sorted(candidates, key=lambda r: len(r["answer"]))[0]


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
    for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=speed):
        if audio is None:
            continue
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()
        chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))

    if not chunks:
        raise RuntimeError(
            "Kokoro returned no audio. Check that espeak-ng is installed, "
            "the voice name is valid, and kokoro>=0.9 is installed."
        )
    return np.concatenate(chunks)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(max(seconds, 0.0) * SAMPLE_RATE), dtype=np.float32)


def build_turn_audio(
    pipeline: KPipeline,
    row: dict[str, Any],
    question_voice: str,
    answer_voice: str,
    speed: float,
) -> np.ndarray:
    """Assemble: lead-in -> question -> logged delay -> (filler -> gap) -> answer.

    The silence after the question equals the logged time from the end of the
    caller's turn (t_start) to the first agent audio (t_first_audio), so the delay
    the caller experienced is preserved. The question uses `question_voice`; the
    filler and answer use `answer_voice`.
    """
    t0 = float(row["t_start"])
    filler = (row.get("filler_text") or "").strip()
    question = (row.get("question_text") or row.get("transcript") or "").strip()

    delay_to_first_audio = float(row["t_first_audio"]) - t0
    answer_at = float(row.get("t_first_answer_audio") or row["t_first_audio"]) - t0

    parts: list[np.ndarray] = [silence(LEAD_IN_S)]
    parts.append(synthesize(pipeline, question, question_voice, speed))

    # Delay between the end of the question and the first agent audio.
    parts.append(silence(delay_to_first_audio))
    elapsed = delay_to_first_audio  # measured from the end of the question

    if filler:
        filler_audio = synthesize(pipeline, filler, answer_voice, speed)
        parts.append(filler_audio)
        elapsed += len(filler_audio) / SAMPLE_RATE
        # Answer begins at its logged time, or shortly after the filler if that ends later.
        parts.append(silence(max(answer_at - elapsed, 0.25)))

    parts.append(synthesize(pipeline, row["answer"], answer_voice, speed))
    return np.concatenate(parts)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("jsonl", type=Path, help="Input JSONL turn log")
    ap.add_argument("--out-dir", type=Path, default=Path("demo_wavs"))
    ap.add_argument(
        "--question-voices",
        default=",".join(DEFAULT_QUESTION_VOICES),
        help="Three comma-separated Kokoro voices for the questions, in the order small,large,turbo",
    )
    ap.add_argument(
        "--answer-voice",
        default=DEFAULT_ANSWER_VOICE,
        help="Kokoro voice used for the filler and answers in all demos",
    )
    ap.add_argument(
        "--lines",
        default=",".join(DEFAULT_LINES),
        help="JSONL line numbers (or 'auto') for small,large,turbo",
    )
    ap.add_argument("--lang", default="a", help="Kokoro lang code (a = American English)")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()

    q_voices = [v.strip() for v in args.question_voices.split(",") if v.strip()]
    lines = [v.strip() for v in args.lines.split(",") if v.strip()]
    if len(q_voices) != len(MODELS):
        raise SystemExit(f"--question-voices needs exactly {len(MODELS)} entries")
    if len(lines) != len(MODELS):
        raise SystemExit(f"--lines needs exactly {len(MODELS)} entries")
    q_voice_for = dict(zip(MODELS, q_voices))
    line_for = dict(zip(MODELS, lines))

    turns = load_turns(args.jsonl)
    print(f"Loaded {len(turns)} turns from {args.jsonl}")
    if not turns:
        raise SystemExit("No turns loaded; nothing to do.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = KPipeline(lang_code=args.lang)

    failures = 0
    for model in MODELS:
        try:
            row = choose_turn(turns, model, line_for[model])
            audio = build_turn_audio(
                pipeline, row, q_voice_for[model], args.answer_voice, args.speed
            )
            out = args.out_dir / f"demo_{model}.wav"
            sf.write(out, audio, SAMPLE_RATE)
            delay = float(row["t_first_audio"]) - float(row["t_start"])
            print(
                f"{model}: line {row['_jsonl_line']} "
                f"question voice={q_voice_for[model]}, answer voice={args.answer_voice} "
                f"-> {out} ({len(audio) / SAMPLE_RATE:.1f}s)"
            )
            print(f"   Q:      {row.get('question_text')}")
            print(f"   delay:  {delay:.2f}s from end of question to first agent audio")
            print(f"   filler: {row.get('filler_text')!r}")
            print(f"   answer: {clean_for_speech(row['answer'])[:120]}")
        except Exception as exc:
            failures += 1
            print(f"{model}: FAILED: {exc!r}")
            traceback.print_exc()

    if failures:
        raise SystemExit(f"{failures} of {len(MODELS)} demos failed.")


if __name__ == "__main__":
    main()