"""Week 6c: high-pass filter for the microphone audio, in integer arithmetic.

Air blowing on the INMP441 (for example from a laptop's fan outlet) shows up as slow
pressure changes of 0.5-2 Hz, sometimes close to full scale. The MIMII recordings the model
was trained on do not have them. A 2nd-order Butterworth high-pass at audio_config.HPF_HZ
(20 Hz) removes them before the log-mel; at 46 Hz, the middle of the lowest mel band, it
takes away only 0.15 dB.

The filter uses integers only, so the C version (firmware/lib/zt_hpf/zt_hpf.h) gives
exactly the same output as this one:
    d    = x[n] - 2 x[n-1] + x[n-2]                       (zeros exactly at 0 Hz)
    acc  = B d 2^FRAC - A1 ys[n-1] - A2 ys[n-2]           (64-bit)
    ys[n] = (acc + 2^(Q-1)) >> Q                          (state with FRAC extra bits)
    y[n] = clamp((ys[n] + 2^(FRAC-1)) >> FRAC, -32768, 32767)
B, A1, A2 are the Butterworth coefficients times 2^Q.

Usage:
    python src/highpass.py           # coefficients, checks against scipy, effect on MIMII
    python src/highpass.py --board   # resets the board (firmware/mic_test) and checks that
                                     # its filter gives the same numbers as this file
"""

import argparse
import re
import sys
import time

import numpy as np

import audio_config as C
from dataset import ROOT

Q = 30       # fraction bits of the coefficients
FRAC = 12    # extra fraction bits of the filter state
HEADER = ROOT / "firmware" / "lib" / "zt_hpf" / "zt_hpf.h"
SELFTEST_N = 16000


def float_coefficients(fc: float = C.HPF_HZ, sr: int = C.SR):
    from scipy.signal import butter
    return butter(2, fc, "highpass", fs=sr)


def int_coefficients(fc: float = C.HPF_HZ, sr: int = C.SR):
    """(B, A1, A2) times 2^Q. The numerator is B * (1, -2, 1), so 0 Hz is removed exactly."""
    b, a = float_coefficients(fc, sr)
    assert np.allclose(b, b[0] * np.array([1, -2, 1]))
    return tuple(int(round(v * 2**Q)) for v in (b[0], a[1], a[2]))


B, A1, A2 = int_coefficients()


def highpass(x: np.ndarray, state=None):
    """int16 samples -> filtered int16 samples, exactly as the firmware does it.
    state: (x1, x2, ys1, ys2) from a previous call, to continue a stream."""
    x1, x2, y1, y2 = state or (0, 0, 0, 0)
    out = np.empty(len(x), np.int16)
    half_q, half_f, b, a1, a2 = 1 << (Q - 1), 1 << (FRAC - 1), B << FRAC, A1, A2
    for i, v in enumerate(x.tolist()):
        acc = b * (v - 2 * x1 + x2) - a1 * y1 - a2 * y2
        y = (acc + half_q) >> Q
        x2, x1, y2, y1 = x1, v, y1, y
        o = (y + half_f) >> FRAC
        out[i] = -32768 if o < -32768 else 32767 if o > 32767 else o
    return out, (x1, x2, y1, y2)


def selftest_signal(n: int = SELFTEST_N) -> np.ndarray:
    """Noise (+-8192) plus a +-16000 square wave with steps every 4000 samples. The same
    signal is made by firmware/mic_test at start-up. The steps push the output past
    full scale, so the clamping is tested too."""
    s, out = 12345, np.empty(n, np.int16)
    for i in range(n):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        v = s >> 16
        v = (v - 65536 if v >= 32768 else v) >> 2
        out[i] = v + (16000 if (i // 4000) % 2 else -16000)
    return out


def fnv1a(y: np.ndarray) -> int:
    """32-bit FNV-1a over the 16-bit samples (same as the firmware)."""
    h = 2166136261
    for v in y.tolist():
        h = ((h ^ (v & 0xFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def check_header():
    text = HEADER.read_text()
    want = {"ZT_HPF_B": B, "ZT_HPF_A1": A1, "ZT_HPF_A2": A2, "ZT_HPF_Q": Q,
            "ZT_HPF_FRAC": FRAC, "ZT_HPF_HZ": C.HPF_HZ}
    bad = []
    for name, v in want.items():
        m = re.search(rf"#define {name}\s+\(?(-?\d+)", text)
        if not m or int(m.group(1)) != v:
            bad.append(f"{name}: header {m.group(1) if m else 'missing'}, Python {v}")
    return bad


def main_check():
    from scipy.signal import lfilter, freqz
    from features import load_wav, windows
    from dataset import IDS

    b, a = float_coefficients()
    print(f"2nd-order Butterworth high-pass at {C.HPF_HZ} Hz, {C.SR} Hz")
    print(f"  float  b = {b[0]:.10f} * (1, -2, 1)   a = (1, {a[1]:.10f}, {a[2]:.10f})")
    print(f"  int    B = {B}  A1 = {A1}  A2 = {A2}  (Q{Q}, state with {FRAC} extra bits)")
    bad = check_header()
    print(f"  {HEADER.relative_to(ROOT)}: " + ("same constants" if not bad else "; ".join(bad)))

    f = np.array([0.5, 1, 2, 5, 10, 15.6, 20, 31.2, 46.4, 93, 200, 1000])
    _, h = freqz(b, a, worN=f, fs=C.SR)
    print("  gain: " + ", ".join(f"{fi:g} Hz {20 * np.log10(abs(hi)):.1f} dB" for fi, hi in zip(f, h)))

    # integer version vs float64 on the self-test signal and on noise
    rng = np.random.default_rng(0)
    for name, x in [("self-test signal", selftest_signal()),
                    ("noise +-20000", rng.integers(-20000, 20001, 32000).astype(np.int16))]:
        y_int, _ = highpass(x)
        y_flt = lfilter(b, a, x.astype(np.float64))
        inside = np.abs(y_flt) < 32767
        err = y_int[inside] - np.round(y_flt[inside])
        print(f"  {name:17s} integer vs float64: largest difference {int(np.abs(err).max())}, "
              f"rms {np.sqrt(np.mean(err.astype(float) ** 2)):.3f} (in 16-bit steps)")
    x = selftest_signal()
    print(f"  self-test checksum {fnv1a(highpass(x)[0]):08x} ({SELFTEST_N} samples)")

    # the filter on MIMII audio: how much does it move the model's input?
    diffs = []
    for mid in IDS:
        for w in sorted((ROOT / "data" / "6dB" / "fan" / mid / "normal").glob("*.wav"))[:3]:
            y = load_wav(w)
            pcm = np.round(y * 32768).clip(-32768, 32767).astype(np.int16)
            hp = highpass(pcm)[0].astype(np.float32) / 32768
            diffs.append((windows(hp) - windows(pcm.astype(np.float32) / 32768)).mean(axis=(0, 2)))
    if diffs:
        d = np.mean(diffs, axis=0)
        print(f"  MIMII fans ({len(diffs)} normal clips), mean change of each mel band after the "
              f"filter: band 0 {d[0]:+.2f} dB, band 1 {d[1]:+.2f} dB, band 2 {d[2]:+.2f} dB, "
              f"bands 3-63 at most {np.abs(d[3:]).max():.3f} dB")
    return not bad


def main_board(port: str):
    from mic_record import open_port
    want = fnv1a(highpass(selftest_signal())[0])
    with open_port(port) as s:
        s.rts = True              # reset; firmware/mic_test runs the self-test at start-up
        time.sleep(0.1)
        s.reset_input_buffer()
        s.rts = False
        t0 = time.time()
        while time.time() - t0 < 10:
            line = s.readline().decode("ascii", "replace").strip()
            if line.startswith("I hpf"):
                print(f"  board: {line}")
                got = int(line.split()[3], 16)
                print(f"  Python checksum {want:08x}: " + ("SAME" if got == want else "DIFFERENT"))
                return got == want
    sys.exit("No 'I hpf' line from the board. Is firmware/mic_test (version 2) flashed?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", action="store_true")
    ap.add_argument("--port")
    args = ap.parse_args()
    if args.board:
        from mic_record import find_port
        ok = main_board(args.port or find_port())
    else:
        ok = main_check()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
