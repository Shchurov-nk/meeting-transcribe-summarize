#!/usr/bin/env python
"""Транскрипция двухдорожечной записи созвона (после record-call.sh).

Использование: python transcribe_call.py <имя-me.wav> <имя-others.wav> [число_собеседников]

Ваша дорожка подписывается «Я» без диаризации (там только ваш голос),
дорожка собеседников проходит диаризацию pyannote. Реплики сливаются
по таймкодам. Результат: <имя>-transcript.txt
"""
import gc
import os
import sys
import time

import torch
import whisperx
from whisperx.diarize import DiarizationPipeline, assign_word_speakers

ME, OTHERS = sys.argv[1], sys.argv[2]
NUM_SPEAKERS = int(sys.argv[3]) if len(sys.argv) > 3 else None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"
MODEL = os.environ.get("WHISPER_MODEL") or ("large-v3" if DEVICE == "cuda" else "large-v3-turbo")

base = ME[: -len("-me.wav")] if ME.endswith("-me.wav") else os.path.splitext(ME)[0]
OUT = f"{base}-transcript.txt"

t0 = time.time()
audio_me = whisperx.load_audio(ME)
audio_others = whisperx.load_audio(OTHERS)
print(f"Дорожки загружены: я {len(audio_me)/16000/60:.1f} мин, собеседники {len(audio_others)/16000/60:.1f} мин", flush=True)

model = whisperx.load_model(MODEL, DEVICE, compute_type=COMPUTE_TYPE, language="ru")
res_me = model.transcribe(audio_me, batch_size=8, language="ru")
res_others = model.transcribe(audio_others, batch_size=8, language="ru")
print(f"Транскрипция готова за {time.time()-t0:.0f} с "
      f"(я: {len(res_me['segments'])} сегм., собеседники: {len(res_others['segments'])} сегм.)", flush=True)

del model
gc.collect()
torch.cuda.empty_cache()

# Выравнивание и диаризация нужны только дорожке собеседников:
# на своей дорожке говорящий и так известен.
if res_others["segments"]:
    align_model, metadata = whisperx.load_align_model(language_code="ru", device=DEVICE)
    res_others = whisperx.align(res_others["segments"], align_model, metadata, audio_others,
                                DEVICE, return_char_alignments=False)
    del align_model
    gc.collect()
    torch.cuda.empty_cache()

    pipeline = DiarizationPipeline(token=None, device=DEVICE)
    kwargs = {"num_speakers": NUM_SPEAKERS} if NUM_SPEAKERS else {}
    diarize_segments = pipeline(audio_others, **kwargs)
    res_others = assign_word_speakers(diarize_segments, res_others)
    print(f"Диаризация готова, всего {time.time()-t0:.0f} с", flush=True)

segments = [
    {"start": s["start"], "end": s["end"], "text": s["text"], "speaker": "Я"}
    for s in res_me["segments"]
] + [
    {"start": s["start"], "end": s["end"], "text": s["text"], "speaker": s.get("speaker", "СОБЕСЕДНИК")}
    for s in res_others["segments"]
]
segments.sort(key=lambda s: s["start"])

with open(OUT, "w", encoding="utf-8") as f:
    prev_speaker = None
    for seg in segments:
        mm, ss = divmod(int(seg["start"]), 60)
        hh, mm = divmod(mm, 60)
        if seg["speaker"] != prev_speaker:
            f.write(f"\n{seg['speaker']} [{hh:02d}:{mm:02d}:{ss:02d}]\n")
            prev_speaker = seg["speaker"]
        f.write(f"{seg['text'].strip()}\n")

speakers = sorted({s["speaker"] for s in segments})
print(f"Говорящие: {', '.join(speakers) or 'нет речи'}")
print(f"Записано: {OUT}")
