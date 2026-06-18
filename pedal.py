#!/usr/bin/env python3
"""
pedal.py — real-time multi-mode reverb pedal.

Runs the Reverb DSP through a low-latency audio stream and reads physical
controls (potentiometers via an MCP3008 ADC, footswitches via GPIO) when run
on a Raspberry Pi. On a PC with no hardware it falls back to keyboard control
so you can develop and test the sound before you solder anything.

Controls (Pi):
    Footswitch A (GPIO 17)  : tap = bypass on/off (LED on GPIO 27 shows active)
    Footswitch B (GPIO 22)  : tap = cycle reverb mode
    Pot 0 (ADC ch0)         : MIX   (dry <-> wet)
    Pot 1 (ADC ch1)         : DECAY (tail length / room size)
    Pot 2 (ADC ch2)         : TONE  (dark <-> bright)
    Pot 3 (ADC ch3)         : SHIMMER amount

Controls (PC fallback, type in the terminal then Enter):
    b = bypass   m = next mode   q = quit
"""

import sys
import threading
import numpy as np
import sounddevice as sd

from reverb import Reverb, MODE_ORDER

SAMPLERATE = 48000     # match your interface; 44100 also fine
BLOCKSIZE  = 128       # lower = less latency, higher = safer against dropouts
CHANNELS   = 1         # mono in / mono out (set to 2 if your card needs it)


class PedalState:
    def __init__(self, sr):
        self.reverb = Reverb(sr)
        self.bypass = False
        self.mix = 0.35            # 0 = dry only, 1 = wet only
        self.mode_idx = MODE_ORDER.index("HALL")
        self.lock = threading.Lock()
        self.apply_mode()

    def apply_mode(self):
        self.reverb.set_mode(MODE_ORDER[self.mode_idx])
        print(f"[mode] {MODE_ORDER[self.mode_idx]}")

    def next_mode(self):
        with self.lock:
            self.mode_idx = (self.mode_idx + 1) % len(MODE_ORDER)
            self.apply_mode()

    def toggle_bypass(self):
        with self.lock:
            self.bypass = not self.bypass
            print(f"[bypass] {'ON (dry)' if self.bypass else 'OFF (effect)'}")


state = PedalState(SAMPLERATE)


def audio_callback(indata, outdata, frames, time_info, status):
    if status:
        # underruns/overruns print here; lower the load or raise BLOCKSIZE
        print(status, file=sys.stderr)

    x = indata[:, 0].astype(np.float32)

    with state.lock:
        bypass = state.bypass
        mix = state.mix
        rev = state.reverb

    if bypass:
        out = x
    else:
        wet = rev.process(x)
        out = (1.0 - mix) * x + mix * wet
        np.clip(out, -1.0, 1.0, out=out)   # safety limiter

    outdata[:, 0] = out
    if outdata.shape[1] > 1:
        outdata[:, 1] = out                # duplicate to right channel


# --------------------------------------------------------------------------- #
#  Hardware controls (Raspberry Pi). Gracefully degrade if libs are missing.   #
# --------------------------------------------------------------------------- #
def start_hardware_controls():
    try:
        from gpiozero import Button, LED, MCP3008
    except Exception:
        return False

    try:
        led = LED(27)
        fs_bypass = Button(17, pull_up=True, bounce_time=0.05)
        fs_mode   = Button(22, pull_up=True, bounce_time=0.05)
        pot_mix     = MCP3008(channel=0)
        pot_decay   = MCP3008(channel=1)
        pot_tone    = MCP3008(channel=2)
        pot_shimmer = MCP3008(channel=3)
    except Exception as e:
        print(f"[hw] no GPIO/ADC ({e}); using keyboard control")
        return False

    led.on()

    def on_bypass():
        state.toggle_bypass()
        (led.off if state.bypass else led.on)()

    fs_bypass.when_pressed = on_bypass
    fs_mode.when_pressed = state.next_mode

    def poll_pots():
        import time
        while True:
            with state.lock:
                state.mix = float(pot_mix.value)
                state.reverb.set_decay(pot_decay.value)
                state.reverb.set_tone(pot_tone.value)
                state.reverb.set_shimmer(pot_shimmer.value)
            time.sleep(0.03)   # ~30 Hz knob updates, smooth and cheap

    threading.Thread(target=poll_pots, daemon=True).start()
    print("[hw] hardware controls active")
    return True


def keyboard_loop():
    print("\nKeyboard control:  b=bypass  m=next mode  q=quit")
    for line in sys.stdin:
        cmd = line.strip().lower()
        if cmd == "b":
            state.toggle_bypass()
        elif cmd == "m":
            state.next_mode()
        elif cmd == "q":
            break


def main():
    print(f"Audio devices:\n{sd.query_devices()}\n")
    print(f"Starting: {SAMPLERATE} Hz, block {BLOCKSIZE}, "
          f"latency ~{1000*BLOCKSIZE/SAMPLERATE:.1f} ms one-way\n")

    have_hw = start_hardware_controls()

    with sd.Stream(samplerate=SAMPLERATE,
                   blocksize=BLOCKSIZE,
                   channels=CHANNELS,
                   dtype="float32",
                   latency="low",
                   callback=audio_callback):
        if have_hw:
            print("Pedal running. Ctrl+C to stop.")
            try:
                threading.Event().wait()
            except KeyboardInterrupt:
                pass
        else:
            keyboard_loop()


if __name__ == "__main__":
    main()
