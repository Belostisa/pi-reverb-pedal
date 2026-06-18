"""
reverb.py — Freeverb-style multi-mode reverb DSP with a shimmer (octave-up) mode.

Pure NumPy + Numba. Runs on a Raspberry Pi (Pi 4/5 recommended) and on a PC.
If Numba isn't installed it still runs (just slower) via a no-op fallback.

Signal chain:
    guitar -> [8 damped feedback comb filters in parallel] -> sum
           -> [4 allpass filters in series] -> wet
    SHIMMER mode additionally feeds the wet signal back into the input
    after pitch-shifting it up one octave, producing the rising "angelic" tail.
"""

import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:                       # numba not installed -> run pure python
    HAVE_NUMBA = False
    def njit(*args, **kwargs):
        def deco(f):
            return f
        # support both @njit and @njit(cache=True)
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return deco


# Freeverb's classic delay-line lengths, tuned for 44.1 kHz. We scale them to
# whatever sample rate the audio device actually uses.
_COMB_44K    = (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)
_ALLPASS_44K = (556, 441, 341, 225)
_STEREO_SPREAD = 23   # not used in mono, kept for reference


# --------------------------------------------------------------------------- #
#  Hot loops (compiled by numba). Recursive feedback filters can't be          #
#  vectorised, so we hand-write the per-sample loops and let numba make them    #
#  fast enough for real time.                                                   #
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _comb(x, buf, idx, fstore, feedback, damp):
    n = x.shape[0]
    out = np.empty(n, dtype=np.float32)
    size = buf.shape[0]
    d2 = 1.0 - damp
    for i in range(n):
        y = buf[idx]
        fstore = y * d2 + fstore * damp     # one-pole lowpass inside the loop
        buf[idx] = x[i] + fstore * feedback
        out[i] = y
        idx += 1
        if idx >= size:
            idx = 0
    return out, idx, fstore


@njit(cache=True)
def _allpass(x, buf, idx, feedback):
    n = x.shape[0]
    out = np.empty(n, dtype=np.float32)
    size = buf.shape[0]
    for i in range(n):
        bufout = buf[idx]
        out[i] = -x[i] + bufout
        buf[idx] = x[i] + bufout * feedback
        idx += 1
        if idx >= size:
            idx = 0
    return out, idx


@njit(cache=True)
def _pitch_shift(x, buf, widx, phase, ratio):
    """Granular octave-up shifter: two overlapping grains, Hann-crossfaded.
    ratio = 2.0 -> up one octave. Artifacts are part of the shimmer charm."""
    n = x.shape[0]
    out = np.empty(n, dtype=np.float32)
    L = buf.shape[0]
    half = L * 0.5
    twopi = 2.0 * np.pi
    for i in range(n):
        buf[widx] = x[i]
        phase += (1.0 - ratio)              # delay shrinks -> pitch rises
        if phase >= L:
            phase -= L
        if phase < 0.0:
            phase += L
        acc = 0.0
        for g in range(2):
            p = phase + g * half            # second grain half a buffer away
            if p >= L:
                p -= L
            rpos = widx - p                 # fractional read position
            if rpos < 0.0:
                rpos += L
            i0 = int(rpos)
            frac = rpos - i0
            i1 = i0 + 1
            if i1 >= L:
                i1 -= L
            s = buf[i0] * (1.0 - frac) + buf[i1] * frac
            w = 0.5 - 0.5 * np.cos(twopi * p / L)   # Hann window hides seams
            acc += s * w
        out[i] = acc
        widx += 1
        if widx >= L:
            widx -= L
    return out, widx, phase


# --------------------------------------------------------------------------- #
#  Presets. Each mode just sets the underlying parameters.                      #
#  feedback (decay/room size 0..1), damp (tone 0..1), pitch ratio, shimmer mix  #
# --------------------------------------------------------------------------- #
MODES = {
    #            feedback  damp   pitch  shimmer
    "ROOM":     dict(feedback=0.70, damp=0.45, pitch=1.0, shimmer=0.0),
    "HALL":     dict(feedback=0.85, damp=0.30, pitch=1.0, shimmer=0.0),
    "PLATE":    dict(feedback=0.80, damp=0.12, pitch=1.0, shimmer=0.0),  # bright
    "CAVE":     dict(feedback=0.92, damp=0.55, pitch=1.0, shimmer=0.0),  # huge/dark
    "SHIMMER":  dict(feedback=0.88, damp=0.28, pitch=2.0, shimmer=0.55), # +1 oct
    "OCTABYSS": dict(feedback=0.90, damp=0.40, pitch=0.5, shimmer=0.45), # -1 oct
}
MODE_ORDER = list(MODES.keys())


class Reverb:
    def __init__(self, samplerate=44100):
        self.sr = samplerate
        scale = samplerate / 44100.0

        self.combs = []
        for d in _COMB_44K:
            size = max(8, int(d * scale))
            self.combs.append({
                "buf": np.zeros(size, dtype=np.float32),
                "idx": 0,
                "fstore": np.float32(0.0),
            })

        self.allpasses = []
        for d in _ALLPASS_44K:
            size = max(8, int(d * scale))
            self.allpasses.append({
                "buf": np.zeros(size, dtype=np.float32),
                "idx": 0,
            })

        # shimmer pitch-shifter state (buffer ~93 ms -> smooth grains)
        psize = 4096
        self.pbuf = np.zeros(psize, dtype=np.float32)
        self.pidx = 0
        self.pphase = 0.0
        self.shimmer_fb = None     # carried feedback block, allocated lazily

        # live parameters (overwritten by set_mode / knobs)
        self.feedback = 0.84
        self.damp = 0.3
        self.pitch = 1.0
        self.shimmer = 0.0
        self.input_gain = 0.015    # Freeverb's fixed input scaling
        self.allpass_fb = 0.5

        self.set_mode("HALL")

    # -- control surface ---------------------------------------------------- #
    def set_mode(self, name):
        p = MODES[name]
        self.feedback = float(p["feedback"])
        self.damp = float(p["damp"])
        self.pitch = float(p["pitch"])
        self.shimmer = float(p["shimmer"])
        self.mode = name

    def set_decay(self, v):    # 0..1 knob -> room size / tail length
        self.feedback = float(np.clip(0.55 + 0.44 * v, 0.0, 0.98))

    def set_tone(self, v):     # 0..1 knob -> darker (1) to brighter (0)
        self.damp = float(np.clip(v, 0.0, 0.95))

    def set_shimmer(self, v):  # 0..1 knob -> how much pitched feedback
        self.shimmer = float(np.clip(v, 0.0, 0.9))

    # -- audio -------------------------------------------------------------- #
    def process(self, x):
        """x: 1-D float32 mono block. Returns the wet signal (same length)."""
        x = np.ascontiguousarray(x, dtype=np.float32)

        if self.shimmer_fb is None or self.shimmer_fb.shape[0] != x.shape[0]:
            self.shimmer_fb = np.zeros_like(x)

        inp = (x + self.shimmer_fb) * self.input_gain

        acc = np.zeros_like(x)
        for c in self.combs:
            o, c["idx"], c["fstore"] = _comb(
                inp, c["buf"], c["idx"], c["fstore"], self.feedback, self.damp)
            acc += o

        sig = acc
        for a in self.allpasses:
            sig, a["idx"] = _allpass(sig, a["buf"], a["idx"], self.allpass_fb)

        if self.shimmer > 0.0 and self.pitch != 1.0:
            shifted, self.pidx, self.pphase = _pitch_shift(
                sig, self.pbuf, self.pidx, self.pphase, self.pitch)
            self.shimmer_fb = (shifted * self.shimmer).astype(np.float32)
        else:
            self.shimmer_fb = np.zeros_like(x)

        return sig
