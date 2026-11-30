// High-pass filter for the microphone audio, before the log-mel (week 6c).
// C port of src/highpass.py, integer arithmetic only, so both give exactly the same
// samples. 2nd-order Butterworth at 20 Hz (audio_config.HPF_HZ), 16 kHz: removes the slow
// pressure changes of air blowing on the microphone; -0.15 dB at 46 Hz, the middle of the
// lowest mel band. Works from C and C++. No dynamic memory; a filter is 16 bytes.
//
//   zt_hpf_t hp;
//   zt_hpf_begin(&hp);
//   zt_hpf_run(&hp, pcm, pcm, n);   // in place is fine
//
// The constants come from `python src/highpass.py`, which also checks that they match.

#ifndef ZT_HPF_H
#define ZT_HPF_H

#include <stdint.h>

#define ZT_HPF_HZ 20
#define ZT_HPF_Q 30                   // fraction bits of the coefficients
#define ZT_HPF_FRAC 12                // extra fraction bits of the filter state
#define ZT_HPF_B (1067795215)         // numerator B * (1, -2, 1), times 2^30
#define ZT_HPF_A1 (-2135557497)       // denominator (1, A1, A2), times 2^30
#define ZT_HPF_A2 (1061881540)

typedef struct {
    int32_t x1, x2;   // last two input samples
    int32_t y1, y2;   // last two outputs, with ZT_HPF_FRAC extra bits
} zt_hpf_t;

static inline void zt_hpf_begin(zt_hpf_t* f) {
    f->x1 = f->x2 = f->y1 = f->y2 = 0;
}

static inline void zt_hpf_run(zt_hpf_t* f, const int16_t* in, int16_t* out, int n) {
    int32_t x1 = f->x1, x2 = f->x2, y1 = f->y1, y2 = f->y2;
    for (int i = 0; i < n; ++i) {
        const int32_t x = in[i];
        // |B d 2^12| < 2^59 and |A y| < 2^60: the sum fits in 64 bits
        const int64_t acc = (int64_t)ZT_HPF_B * (x - 2 * x1 + x2) * (1 << ZT_HPF_FRAC) -
                            (int64_t)ZT_HPF_A1 * y1 - (int64_t)ZT_HPF_A2 * y2;
        const int32_t y = (int32_t)((acc + ((int64_t)1 << (ZT_HPF_Q - 1))) >> ZT_HPF_Q);
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = y;
        const int32_t o = (y + (1 << (ZT_HPF_FRAC - 1))) >> ZT_HPF_FRAC;
        out[i] = (int16_t)(o < -32768 ? -32768 : o > 32767 ? 32767 : o);
    }
    f->x1 = x1;
    f->x2 = x2;
    f->y1 = y1;
    f->y2 = y2;
}

#endif
