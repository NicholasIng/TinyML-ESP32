# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Machine-sound anomaly detection on an ESP32-S3 + INMP441 microphone (student "Zhuanti" project).
A frozen int8 CNN turns each 1 s of 16 kHz audio into a 32-number embedding; a small on-device
calibration (diagonal Mahalanobis, 448 bytes of state) adapts to a new machine from 10–30 s of
normal audio, then a burn-in sets the threshold and a 9-of-12 vote raises the alarm. Data is the
MIMII fan set. `README.md` has results and the full run-through; `notes.md` is the week-by-week lab
log with every measurement and design decision. Read the relevant `notes.md` section before
changing a part.

## Project rules (from the project owner)

- Calibration must beat a plain threshold re-tune; never use full covariance (diagonal or
  Ledoit-Wolf shrinkage only).
- Prove every change in Python first, then port. On-device code is portable C/C++: fixed-size
  arrays, no dynamic memory, no ESP-specific code in `firmware/lib/`.
- `src/audio_config.py` is the single source of truth for the audio front end (16 kHz mono
  channel 0, n_fft 1024 periodic Hann, hop 512, 64 Slaney mels 0–8000 Hz, power, dB =
  10·log10(max(x, 1e-10)), center=False → 64×30 per 1 s). Changing it means regenerating
  `firmware/lib/zt_logmel/zt_logmel_tables.h` (`python src/export_logmel_tables.py`) and
  updating `notes.md`.
- Never commit `data/`, `venv/`, model files (`models/`, `*.keras`, `*.tflite`) or
  `firmware/generated/` (all git-ignored).
- No Claude/AI attribution in commits or files (no Co-Authored-By lines).

## Commands

Python 3.13 venv in `venv/` (`venv\Scripts\python.exe` on this Windows machine). Run every script
from the repo root as `python src/<script>.py`; scripts import each other as top-level modules and
find the repo via `dataset.ROOT`. There is no test framework or linter: the `test_*.py` scripts
are the tests and print PASS/FAIL or explicit comparisons.

```
python src/check_data.py                  # MIMII layout: data/<snr>/fan/id_XX/{normal,abnormal}/*.wav
python src/cache_features.py --snr=-6dB   # log-mel cache per noise level ("=" needed for -6dB)
python src/train.py --name fan_v1 --snrs 6dB 0dB --classes id_snr --mixup 0.5
python src/evaluate.py --model fan_v1_int8 --conditions="6dB>6dB,6dB>-6dB"   # fit>test pairs
python src/convert_tflite.py --model fan_v1
python src/calib_experiment.py --suffix _int8 --tag _int8
```

C/C++ checked against Python on the PC (need g++ / MinGW-w64, the int8 models and the wavs):
```
python src/test_cpp_logmel.py            # zt_logmel vs features.py (--clips 10 for 240 clips)
python src/test_cpp_calib.py              # zt_calib vs calibration.py (--all for every fan)
python src/highpass.py                    # zt_hpf constants and integer filter vs scipy
```

Firmware (PlatformIO with ESP-IDF 6.1, `espressif32@8.0.0`, installed in `~/.platformio/penv`,
not in the project venv; the board is on COM4 through an FTDI FT232R):
```
cd firmware/mic_test    && ~/.platformio/penv/Scripts/pio.exe run -t upload --upload-port COM4
python src/mic_record.py --monitor | --seconds 10 --name X | --check X.wav [--highpass]
python src/highpass.py --board            # board's filter self-test vs Python

python src/test_device.py --prepare       # writes firmware/generated/* (model, factory, clips)
cd firmware/device_test && ~/.platformio/penv/Scripts/pio.exe run -t upload --upload-port COM4
python src/test_device.py                 # resets the board, compares every value with Python
# pio run -e esp32s3_ref: same firmware with TFLM reference kernels instead of ESP-NN
```

## Architecture

Python is the reference; every on-device piece has a Python twin and a script that proves they
match.

| stage | Python reference | on-device | match check |
|---|---|---|---|
| mic high-pass 20 Hz (mic audio only, not MIMII) | `highpass.py` | `firmware/lib/zt_hpf/zt_hpf.h` (C, integer) | bit-identical, `highpass.py [--board]` |
| log-mel → int8 window | `features.py`, `tflite_runner.quantize` | `firmware/lib/zt_logmel` (C++) | `test_cpp_logmel.py` |
| int8 CNN → 32-d embedding | `tflite_runner.Int8Embedder` | TFLite Micro + ESP-NN | `test_device.py` |
| calibration, burn-in, vote, score | `calibration.py` | `firmware/lib/zt_calib` (C++) | `test_cpp_calib.py` |

- **Training side**: `dataset.py` holds the fixed split (abnormal clips are never used for
  training or fitting); `train.py` trains a classifier on normal clips and saves only the part up
  to the `embedding` layer; `convert_tflite.py` makes it fully int8. `loo_id_XX` models leave one
  fan out for the unseen-machine tests.
- **Factory → device**: `calibration.fit_source` runs on the PC on factory data and produces
  constants (means, variances, small tables); `export_factory.py` writes them with the model's
  int8 scales into the generated header `zt_factory.h`. Only `calibrate`/`score` logic runs on
  the device.
- **Firmware projects** (`firmware/*/`) each have their own `platformio.ini`, `sdkconfig.defaults`
  and `src/CMakeLists.txt` that pull shared code from `../../lib/*` and `../../generated`.
  `set(COMPONENTS src __pio_env)` in the project CMakeLists keeps builds small (without it
  ESP-IDF builds every component and GCC crashed). Console is UART0 at 921600
  (`CONFIG_ESP_CONSOLE_UART_CUSTOM=y` is required in IDF 6 to change the speed).
- **Board ↔ PC protocol** is plain text lines: `I` info, `L` levels, `A <seq> <checksum> <base64>`
  audio (mic_test); `Q`/`E` hex model input/embedding, `S` scores, `T` timings, `M` memory,
  `D done`, `X <error>` (device_test). The PC opens the port with DTR/RTS low so it does not reset
  the board, and resets it on purpose with an RTS pulse.

## Gotchas

- TFLite on the PC uses XNNPACK by default, which rounds differently from the TFLM kernels on the
  board; `Int8Embedder(..., reference=True)` uses the reference kernels, which match the board.
- `offset_db` (mic level correction added in `zt_logmel`) = training mean (−34.6 dB, from
  `models/fan_v1_int8.json`) − the recording's mean log-mel dB; it must come from the monitored
  machine, not a quiet room.
- The USB-UART link drops/garbles some `A` lines (checksum catches them, gaps become silence);
  this does not affect on-device processing.

## Current state and next steps (2026-12-01)

Done: weeks 1–6c (see `notes.md`). The whole chain ran on the board on MIMII clips stored in
flash (`device_test`, scores within 1.1% of Python, 79 ms per 1 s window). The INMP441 is
soldered, wired as in `notes.md` week 6a, and works with `mic_test` version 2 (20 Hz high-pass on
the board, bit-identical to Python). No real fan has been bought; test machines planned: the
laptop's own fan (steady CPU load so its speed stays fixed, mic beside the outlet, not in the air
stream) and MIMII clips played through a speaker for real faults. Reports must say which was used.

Next, in order:
1. USB link losses (0.1–11% of `A` lines, a short fragment repeated in place of about one line,
   mostly right after the port opens): try the ESP32-S3's own USB port if the board has one.
2. Real-time firmware joining `mic_test` and `device_test`: I2S → `zt_hpf` → `zt_logmel` (with
   offset_db) → TFLM → `zt_calib`; button to start calibration, LED for the alarm, calibrated model
   saved to flash (NVS).
3. offset_db and a first live test on the real target machine.
4. Optional: rerun the int8 calibration experiment with `Int8Embedder(reference=True)`, since all
   earlier PC numbers used XNNPACK embeddings.
