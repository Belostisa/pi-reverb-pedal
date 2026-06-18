# Raspberry Pi Reverb Pedal

A DIY digital guitar reverb pedal: Raspberry Pi + audio HAT, in a metal stompbox
enclosure, running a multi-mode reverb (Room, Hall, Plate, Cave, Shimmer, Octabyss).

---

## 1. The hard truth about audio on a Pi

A guitar puts out a **weak, high-impedance signal** (~100 mV, hundreds of kΩ).
The Pi has **no usable audio input** and its PWM "audio out" is noisy garbage for
music. So 90% of building this pedal is getting clean, low-latency audio in and
out. You have two realistic paths:

### Option A — Pisound HAT (recommended, easiest, best)
[Blokas Pisound](https://blokas.io/pisound/) is a HAT built specifically for this.
It has a proper **1/4" instrument input with the right impedance/preamp**, stereo
out, MIDI, and two onboard controls. Stacks on the Pi's GPIO header. This is what
most Pi-pedal builders use. ~£70–90.

### Option B — HiFiBerry DAC+ ADC / generic USB interface (cheaper, more work)
A line-level ADC HAT (e.g. HiFiBerry DAC+ ADC) or a class-compliant USB interface
(Behringer UCA222, Focusrite Scarlett Solo, etc.). These are **line level**, so you
must build/buy a small **instrument preamp + buffer** (a single op-amp like a TL072
in a non-inverting gain stage with ~1 MΩ input impedance) to lift the guitar up to
line level *before* the ADC, and a buffer on the way out. More soldering, lower cost.

> Built-in headphone jack / cheap USB dongles will work for *testing the code* but
> add hum and latency — not gig-worthy.

---

## 2. Shopping list

| Part | Notes |
|---|---|
| Raspberry Pi 4 (2GB+) or Pi 5 | Pi Zero 2 W works but tight on DSP headroom |
| Audio I/O | **Pisound HAT** (recommended) *or* DAC+ADC HAT + TL072 preamp |
| 1590BB / 125B aluminium enclosure | The classic metal stompbox box |
| 2× momentary SPST footswitches | Bypass + mode select |
| 1× LED + 470Ω resistor | Effect-on indicator |
| 4× 10kΩ linear potentiometers (B10K) | Mix / Decay / Tone / Shimmer |
| MCP3008 ADC chip | Pi has no analog input; this reads the pots over SPI (skip if using Pisound's onboard ADC) |
| 2× 1/4" mono jack sockets | Input + output |
| 9–12V → 5V regulator / USB-C power, or a quality power bank | Pi needs clean 5V/3A |
| Hookup wire, heatshrink, standoffs | |

> **Latency reality check:** software bypass is fine for most. If you want
> *true bypass* (analog signal when off), add a 2-pole relay + the bypass footswitch
> switching the audio path directly, not through the Pi.

---

## 3. Wiring

**Guitar signal**
```
Input jack tip ──> (Pisound input)   OR   ──> TL072 preamp ──> ADC input
ADC/DAC output  ──> Output jack tip
Both jack sleeves ──> ground
```

**Footswitches (GPIO, internal pull-ups, switch to GND)**
```
GPIO17 ── footswitch A ── GND      (bypass toggle)
GPIO22 ── footswitch B ── GND      (cycle mode)
```

**LED**
```
GPIO27 ── 470Ω ── LED ── GND       (lit = effect active)
```

**Potentiometers via MCP3008** (only if you're not using Pisound's ADC)
```
Pot outer pins: 3V3 and GND
Pot wiper ──> MCP3008 CH0..CH3
MCP3008 <-> Pi SPI:  VDD/VREF=3V3, AGND/DGND=GND,
                     CLK=GPIO11, DOUT=GPIO9, DIN=GPIO10, CS=GPIO8
```
Enable SPI: `sudo raspi-config` → Interface Options → SPI → On.

---

## 4. Software setup (on the Pi)

```bash
sudo apt update
sudo apt install -y python3-pip libportaudio2 python3-numpy
pip3 install --break-system-packages sounddevice numba gpiozero spidev

# Low-latency audio: give your user real-time priority
sudo usermod -aG audio $USER
# in /etc/security/limits.d/audio.conf:   @audio - rtprio 95 / - memlock unlimited

cd pi-reverb-pedal
python3 pedal.py
```

On first run, note the audio device list it prints. If the wrong card is used,
set it explicitly, e.g. `sd.default.device = "pisound"` near the top of `pedal.py`,
or use `python3 -m sounddevice` to find indices.

**Tuning latency:** start with `BLOCKSIZE = 128` at 48 kHz (~2.7 ms/block).
If you hear crackles (xruns), raise to 256 or 512. If Numba isn't installed it
*will* crackle — install it.

**Auto-start on boot** (so it behaves like a real pedal): add a systemd service
or an `@reboot` cron entry running `python3 /home/pi/pi-reverb-pedal/pedal.py`.

---

## 5. Enclosure assembly

1. Drill the 1590BB: two jacks (one each short side), two footswitches + LED on
   top, four pot holes across the top, a slot/hole for power and for the Pi's
   cooling if needed.
2. Mount the Pi on standoffs inside; HAT stacks on top.
3. Wire jacks, switches, LED, pots to the Pi/HAT per section 3.
4. Keep the audio input wiring short and away from the power wiring to cut hum.
   Bond the enclosure to ground (jack sleeves to the metal box) — the metal box is
   your shield.
5. Power it from a clean 5V source. Pi audio is sensitive to dirty power; a good
   regulated supply or a USB power bank dramatically lowers noise.

---

## 6. The reverb modes (in code)

Edit `MODES` in `reverb.py` to taste:

| Mode | Character |
|---|---|
| ROOM | tight, short |
| HALL | long, smooth |
| PLATE | bright, dense |
| CAVE | huge, dark, very long |
| **SHIMMER** | hall + **octave-up** pitch-shifted feedback (the rising, choral tail) |
| OCTABYSS | huge + **octave-down** feedback (sub, ambient) |

Knobs map to: **Mix**, **Decay** (room size/tail), **Tone** (damping), **Shimmer** (amount of pitched feedback).

The DSP is a classic **Freeverb** (8 parallel damped feedback comb filters → 4
series allpass filters). Shimmer adds a granular pitch-shifter in the feedback
loop — that's what creates the "angelic" octave-up wash.

---

## 7. Testing on your PC first

You don't need the Pi to develop the sound. Plug a guitar/interface into your
computer and run `python3 pedal.py` — with no GPIO present it uses keyboard
control: `b` = bypass, `m` = next mode, `q` = quit. Tweak `MODES`/knob ranges,
get the tone you like, then move it to the Pi.
