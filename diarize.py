#!/usr/bin/env python
"""Диаризация (определение говорящих) поверх результата transcribe.py.

Использование: python diarize.py <аудио или видео> [число_говорящих]
Читает <имя>-transcript.json рядом с записью, пишет <имя>-transcript.txt —
текст с метками SPEAKER_NN и таймкодами.
Токен Hugging Face берётся из `hf auth login` (нужен при первом скачивании модели).
"""
import json
import os
import sys

import torch
import whisperx
from whisperx.diarize import DiarizationPipeline, assign_word_speakers

AUDIO = sys.argv[1]
NUM_SPEAKERS = int(sys.argv[2]) if len(sys.argv) > 2 else None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE = os.path.splitext(AUDIO)[0]
OUT = f"{BASE}-transcript.txt"

with open(f"{BASE}-transcript.json", encoding="utf-8") as f:
    result = json.load(f)

audio = whisperx.load_audio(AUDIO)
pipeline = DiarizationPipeline(token=None, device=DEVICE)
kwargs = {"num_speakers": NUM_SPEAKERS} if NUM_SPEAKERS else {}
diarize_segments = pipeline(audio, **kwargs)
result = assign_word_speakers(diarize_segments, result)

with open(OUT, "w", encoding="utf-8") as f:
    prev_speaker = None
    for seg in result["segments"]:
        speaker = seg.get("speaker", "UNKNOWN")
        mm, ss = divmod(int(seg["start"]), 60)
        hh, mm = divmod(mm, 60)
        if speaker != prev_speaker:
            f.write(f"\n{speaker} [{hh:02d}:{mm:02d}:{ss:02d}]\n")
            prev_speaker = speaker
        f.write(f"{seg['text'].strip()}\n")

speakers = sorted({s.get("speaker", "UNKNOWN") for s in result["segments"]})
print(f"Говорящих найдено: {len(speakers)} — {', '.join(speakers)}")
print(f"Записано: {OUT}")
