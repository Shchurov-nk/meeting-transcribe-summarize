#!/usr/bin/env python
"""Транскрипция русской речи через WhisperX (faster-whisper).

Использование: python transcribe.py <аудио или видео>
Результат: <имя>-transcript.json рядом с записью (сегменты с пословными
таймкодами) — сырьё для diarize.py.

На GPU (NVIDIA) используется large-v3, на CPU — large-v3-turbo (в разы быстрее).
Модель можно задать явно переменной окружения WHISPER_MODEL.
"""
import gc
import json
import os
import sys
import time

import torch
import whisperx

AUDIO = sys.argv[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"
MODEL = os.environ.get("WHISPER_MODEL") or ("large-v3" if DEVICE == "cuda" else "large-v3-turbo")
OUT = f"{os.path.splitext(AUDIO)[0]}-transcript.json"

t0 = time.time()
audio = whisperx.load_audio(AUDIO)
print(f"Аудио загружено: {len(audio) / 16000 / 60:.1f} мин; устройство: {DEVICE}, модель: {MODEL}", flush=True)

model = whisperx.load_model(MODEL, DEVICE, compute_type=COMPUTE_TYPE, language="ru")
result = model.transcribe(audio, batch_size=8, language="ru")
print(f"Транскрипция готова за {time.time() - t0:.0f} с, сегментов: {len(result['segments'])}", flush=True)

del model
gc.collect()
torch.cuda.empty_cache()

# Выравнивание по словам — нужно, чтобы потом точно привязать слова к говорящим
align_model, metadata = whisperx.load_align_model(language_code="ru", device=DEVICE)
result = whisperx.align(result["segments"], align_model, metadata, audio, DEVICE, return_char_alignments=False)
print(f"Выравнивание готово, всего {time.time() - t0:.0f} с", flush=True)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)

print(f"Записано: {OUT}", flush=True)
