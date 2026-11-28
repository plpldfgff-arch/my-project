#!/usr/bin/env python3
"""Original instrumental score for the 60-second film.
Usage: python موسيقى_الفيلم.py /path/to/UprightPianoKW-20220221.sf2 /path/to/score.wav
Dependencies: numpy, soundfile, pyfluidsynth and the FluidSynth shared library.
Piano samples: Upright Piano KW, FreePats, CC0 1.0:
https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html
The composition and soft synthesized pad are generated here; there is no voice.
"""
from __future__ import annotations
import math, random, sys
import numpy as np
import soundfile as sf
import fluidsynth

if len(sys.argv)!=3:
    raise SystemExit(__doc__)
bank,output=sys.argv[1:]
SR=48000; DURATION=60.0; BEAT=60/72; BAR=4*BEAT
n=int(SR*DURATION)
rng=random.Random(932718)
# Eighteen measures at 72 beats per minute = exactly one minute.
chords={
 'Am':([45,52,57,60],[57,60,64]),
 'F': ([41,48,53,57],[57,60,65]),
 'Dm':([38,45,50,53],[57,62,65]),
 'E7':([40,47,52,56],[56,59,62]),
 'C': ([36,43,48,52],[55,60,64]),
 'G': ([43,50,55,59],[55,59,62]),
 'AmE':([40,48,52,57],[57,60,64]),
 'CE':([40,48,52,55],[55,60,64]),
}
progression=['Am','F','Dm','E7','Am','F','Dm','E7',
             'Am','F','C','G','Dm','AmE','F','CE','G','C']
# Each tuple is beat within the bar, MIDI note, and held length in beats.
melody=[
 [(0.70,69,1.1),(2.05,72,.85),(3.10,76,.70)],
 [(0.20,72,1.0),(1.50,69,.9),(2.85,67,.90)],
 [(0.25,65,1.3),(2.05,69,.8),(3.05,72,.65)],
 [(0.15,71,.8),(1.20,68,.85),(2.55,64,1.2)],
 [(0.55,69,.9),(1.70,72,.85),(2.85,76,.9)],
 [(0.20,77,.7),(1.10,76,1.0),(2.75,72,1.1)],
 [(0.45,74,.8),(1.55,72,1.0),(2.95,69,.9)],
 [(0.35,68,.8),(1.45,71,.8),(2.75,76,1.1)],
 [(0.80,69,1.2),(2.50,67,.9),(3.60,64,.5)],
 [(0.50,65,1.2),(2.35,69,1.2)],
 [(0.45,67,1.0),(1.85,64,.9),(3.10,60,.7)],
 [(0.55,62,1.1),(2.05,67,.85),(3.10,71,.7)],
 [(0.35,65,1.1),(1.90,69,.9),(3.15,74,.7)],
 [(0.15,72,1.0),(1.60,69,.9),(2.90,64,1.0)],
 [(0.45,69,1.0),(1.80,72,.85),(3.00,77,.8)],
 [(0.15,76,1.0),(1.55,72,.85),(2.95,67,1.0)],
 [(0.35,71,1.0),(1.80,74,.9),(2.90,67,.8)],
 [(0.30,72,.9),(1.35,76,.85),(2.35,79,.7),(3.15,72,.8)],
]
events=[]
def note(time,pitch,length,velocity):
    if time<0 or time>=DURATION: return
    events.append((int(time*SR),1,pitch,velocity))
    events.append((int(min(time+length,DURATION)*SR),0,pitch,0))
for i,name in enumerate(progression):
    low,pad=chords[name];base=i*BAR
    # Left hand: spacious broken chords, not a mechanical beat.
    pattern=[(0,0,1.8),(1,1,1.6),(2,2,1.45),(3,3,1.25)]
    for j,(beat,degree,length) in enumerate(pattern):
        velocity=37+(2 if j in (0,2) else 0)+(3 if 4<=i<8 else 0)
        note(base+beat*BEAT+rng.uniform(-.016,.016),low[degree],length*BEAT,velocity+rng.randint(-2,2))
    for beat,pitch,length in melody[i]:
        velocity=51+(2 if 4<=i<8 else 0)-(4 if 8<=i<14 else 0)+(3 if i>=14 else 0)
        note(base+beat*BEAT+rng.uniform(-.025,.025),pitch,length*BEAT,velocity+rng.randint(-3,3))

# Fluidsynth renders the CC0 samples offline, without an audio device.
fs=fluidsynth.Synth(gain=.48,samplerate=SR,channels=16,**{'synth.cpu-cores':1,'synth.chorus.active':0})
fs.set_reverb(roomsize=.72,damping=.40,width=78,level=.32)
sfid=fs.sfload(bank)
if sfid<0: raise RuntimeError('could not load piano sample bank')
fs.program_select(0,sfid,0,0)
piano=np.zeros((n,2),np.float32)
position=0
for sample,kind,pitch,velocity in sorted(events):
    sample=min(n,sample)
    if sample>position:
        buf=fs.get_samples(sample-position).reshape(-1,2).astype(np.float32)/32768.0
        piano[position:sample]=buf;position=sample
    if kind: fs.noteon(0,pitch,velocity)
    else: fs.noteoff(0,pitch)
if position<n: piano[position:]=fs.get_samples(n-position).reshape(-1,2).astype(np.float32)/32768.0
fs.delete()

# A very quiet, slow-attack pad gives continuity under the room's time-lapse.
# Built from detuned sines; its level is calibrated against the actual piano.
pad=np.zeros_like(piano)
for i,name in enumerate(progression):
    start=max(0,int((i*BAR-.25)*SR));stop=min(n,int(((i+1)*BAR+1.1)*SR))
    t=np.arange(stop-start,dtype=np.float32)/SR
    a=np.clip(t/1.15,0,1);a=a*a*(3-2*a)
    r=np.clip((stop-start)/SR-t,0,1);r=r*r*(3-2*r)
    env=a*r
    for j,pitch in enumerate(chords[name][1]):
        f=440*2**((pitch-69)/12); phase=j*1.91+i*.17
        for c,detune in enumerate([.9993,1.0007]):
            v=np.sin(2*np.pi*f*detune*t+phase)+.12*np.sin(2*np.pi*2*f*detune*t+phase)
            pad[start:stop,c]+=env*v/3
piano_rms=float(np.sqrt(np.mean(piano*piano)));pad_rms=float(np.sqrt(np.mean(pad*pad)))
if pad_rms: pad*=piano_rms*.15/pad_rms
mix=piano+pad
fadein=np.clip(np.arange(n,dtype=np.float32)/(SR*.8),0,1)
fadeout=np.clip((n-np.arange(n,dtype=np.float32))/(SR*1.8),0,1)
mix*=np.minimum(fadein,fadeout)[:,None]
peak=float(np.max(np.abs(mix)))
if peak:mix*=.72/peak
sf.write(output,mix,SR,subtype='PCM_16')
print('sample_rate',SR,'duration',DURATION,'peak',float(np.max(np.abs(mix))),'rms',float(np.sqrt(np.mean(mix*mix))),'notes',len(events)//2)
