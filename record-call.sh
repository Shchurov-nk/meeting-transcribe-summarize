#!/usr/bin/env bash
# Локальная запись созвона в две дорожки (только Linux с PipeWire):
#   <имя>-me.wav     — ваш микрофон (источник по умолчанию в системе)
#   <имя>-others.wav — звук собеседников (монитор устройства вывода по умолчанию)
#
# Использование: ./record-call.sh [имя]     остановка — Ctrl+C
# Имя по умолчанию: call-ГГГГММДД-ЧЧММСС
set -euo pipefail

# Микрофон: по умолчанию системный источник. Другой — через переменную окружения,
# например: MIC_TARGET=alsa_input.hw_USB_0 ./record-call.sh
# (имена источников: wpctl status / pw-cli ls Node)
MIC_TARGET="${MIC_TARGET:-@DEFAULT_AUDIO_SOURCE@}"

name="${1:-call-$(date +%Y%m%d-%H%M%S)}"

node_name() { wpctl inspect "$1" | sed -n 's/.*node\.name = "\([^"]*\)".*/\1/p' | head -1; }
sink=$(node_name @DEFAULT_AUDIO_SINK@)
mic="$MIC_TARGET"
[[ "$mic" == @* ]] && mic=$(node_name "$mic")

echo "Собеседники (монитор вывода): $sink"
echo "Ваш микрофон:                 $mic"
echo "Пишу в ${name}-*.wav — Ctrl+C, чтобы остановить."

pw-record -P '{ stream.capture.sink = true }' --target "$sink" "${name}-others.wav" &
p_others=$!
pw-record --target "$mic" "${name}-me.wav" &
p_me=$!

stop() {
    kill -INT "$p_others" "$p_me" 2>/dev/null || true
    wait "$p_others" "$p_me" 2>/dev/null || true
    echo
    echo "Готово:"
    ls -lh "${name}-me.wav" "${name}-others.wav"
}
trap stop INT TERM

wait "$p_others" "$p_me" || true
