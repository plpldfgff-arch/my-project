"""Original synthetic, instrumental 9-second sound bed; no voices or samples.

Usage: python صوت_الحديقة.py /path/to/output.wav
Requires numpy and scipy. The notes, ambience and bin impact are synthesized.
"""
from __future__ import annotations
import sys
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48_000
DURATION = 9.0
n = int(SR * DURATION)
stereo = np.zeros((n, 2), dtype=np.float64)
rng = np.random.default_rng(412711)


def add_note(at: float, midi: int, velocity: float, pan: float = 0.0, tail: float = 2.7):
    start = int(at * SR)
    size = min(int(tail * SR), n - start)
    if size <= 0:
        return
    x = np.arange(size) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    # A quiet struck/soft piano-like tone with several independently decaying
    # partials. No recorded sound library or third-party composition is used.
    attack = 1 - np.exp(-x / 0.009)
    fundamental = np.sin(2*np.pi*f*x) * np.exp(-x/1.55)
    second = .22*np.sin(2*np.pi*f*2.001*x + .14) * np.exp(-x/.82)
    third = .085*np.sin(2*np.pi*f*3.008*x + .3) * np.exp(-x/.37)
    fourth = .025*np.sin(2*np.pi*f*4.017*x + .7) * np.exp(-x/.22)
    note = velocity * attack * (fundamental + second + third + fourth)
    left = np.sqrt((1 - pan) / 2)
    right = np.sqrt((1 + pan) / 2)
    stereo[start:start+size, 0] += note * left
    stereo[start:start+size, 1] += note * right


# A small, original and intentionally simple melodic phrase.
melody = [
    (.38,64,.105,-.14),(.94,67,.10,.10),(1.52,69,.09,.15),
    (2.17,67,.092,-.08),(2.92,64,.10,-.15),(3.48,62,.095,.08),
    (4.18,60,.10,-.12),(4.90,64,.085,.12),(5.53,67,.09,.16),
    (6.30,69,.080,-.05),(7.10,67,.082,.11),(7.75,64,.09,-.06),
    (8.25,60,.105,.02),
]
for at, midi, v, pan in melody:
    add_note(at, midi, v, pan)
# Gentle, low-register arpeggios suggest harmony without masking the action.
for at, pitches in [(0.12,(48,55,60)),(2.72,(45,52,57)),(5.03,(41,48,57)),(7.35,(48,55,60))]:
    for j, note in enumerate(pitches):
        add_note(at+j*.21, note, .045-(j*.004), (-.2,.15,0)[j], 3.0)

# Light stereo echo/reverberation, short and low in the mix.
dry = stereo.copy()
for delay, gain, cross in [(.071,.13,True),(.139,.095,False),(.221,.055,True),(.318,.035,False)]:
    k = int(delay*SR)
    src = dry[:n-k, ::-1] if cross else dry[:n-k]
    stereo[k:] += gain * src

# Synthetic soft outdoor air; this is filtered noise, not an animal recording.
noise = rng.normal(0, 1, n)
noise = signal.sosfilt(signal.butter(3, [300, 1900], btype='bandpass', fs=SR, output='sos'), noise)
x = np.arange(n)/SR
noise *= .009 * (.7 + .3*np.sin(2*np.pi*.13*x+.8))
stereo[:, 0] += noise*.75
stereo[:, 1] += np.roll(noise, 330)*.75

# A small hollow plastic/bin impact as the bottle reaches the bottom (~6.93 s).
start = int(6.93*SR); length = min(int(.34*SR),n-start)
x = np.arange(length)/SR
thump = (np.sin(2*np.pi*155*x) + .38*np.sin(2*np.pi*238*x+.3))*np.exp(-x/0.075)
rattle = rng.normal(0,1,length)*np.exp(-x/0.036)
rattle = signal.sosfilt(signal.butter(2, [650, 3500], btype='bandpass', fs=SR, output='sos'),rattle)
effect = .035*thump + .012*rattle
stereo[start:start+length, 0] += effect*.8
stereo[start:start+length, 1] += effect*.8

# No abrupt start or end; preserve headroom and avoid clipping.
fades = np.minimum(np.clip(np.arange(n)/(SR*.35),0,1), np.clip((n-1-np.arange(n))/(SR*.70),0,1))
stereo *= fades[:,None]
peak = float(np.max(np.abs(stereo)))
if peak > 0:
    stereo *= .67/peak
out = np.int16(np.clip(stereo, -1, 1)*32767)
path = sys.argv[1] if len(sys.argv)>1 else 'صوت_الحديقة.wav'
wavfile.write(path, SR, out)
print(f'{path}: {DURATION:.3f}s, {SR} Hz stereo, peak {np.max(np.abs(stereo)):.4f}, RMS {np.sqrt(np.mean(stereo**2)):.4f}')
