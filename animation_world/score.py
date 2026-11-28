"""Original synthesized ambient score + very light footfalls; no samples."""
from __future__ import annotations
from pathlib import Path
import wave
import numpy as np


def make_score(path:Path,duration=12.0,sample_rate=48000):
    """موسيقى بأي مدة: كانت الأوتار أربعة ثابتة تنتهي عند ١٢.٦ ثانية، فكان
    أي فيلم أطول يمرّ في صمت. الآن الدورة تتكرّر بتقدّم هارموني وبطبقة ريح
    ونقرات متفرقة، فالمدة معامل لا سقف."""
    n=round(duration*sample_rate);t=np.arange(n,dtype=np.float64)/sample_rate
    stereo=np.zeros((n,2),dtype=np.float64)
    # Soft overlapping chord beds, generated as fundamental + weak overtones.
    cycle=[[130.81,164.81,196.00,246.94],
           [174.61,220.00,261.63,329.63],
           [110.00,164.81,196.00,261.63],
           [98.00,146.83,196.00,246.94]]
    step=3.0 if duration<30 else 5.4
    chords=[]
    time=0.0
    index=0
    while time<duration:
        chords.append((time,cycle[index%len(cycle)]))
        index+=1
        time+=step
    for start,freqs in chords:
        local=t-start;length=step*1.35
        envelope=np.clip(local/.8,0,1)*np.clip((length-local)/1.0,0,1)
        envelope=np.sin(envelope*np.pi/2)**2
        for k,f in enumerate(freqs):
            pad=(np.sin(2*np.pi*f*local)+.16*np.sin(2*np.pi*(2*f)*local))*envelope
            stereo[:,0]+=.0080*pad*(.9+.1*np.cos(k*1.7))
            stereo[:,1]+=.0080*pad*(.9+.1*np.sin(k*1.6))
    # Sparse, warm plucked notes with a quiet stereo echo.
    notes=[(.70,659.25),(2.15,783.99),(3.85,698.46),(5.45,659.25),
           (7.15,587.33),(8.85,659.25),(10.25,783.99)]
    for onset,f in notes:
        for ear,delay in ((0,0.0),(1,.035)):
            local=t-onset-delay;positive=np.maximum(local,0)
            env=(1-np.exp(-positive/.018))*np.exp(-positive/1.25)*(local>=0)
            tone=np.sin(2*np.pi*f*positive)+.28*np.exp(-positive/.35)*np.sin(4*np.pi*f*positive)
            stereo[:,ear]+=.020*env*tone
            echo=np.maximum(local-.23,0)
            eenv=(1-np.exp(-echo/.018))*np.exp(-echo/1.2)*(local>=.23)
            stereo[:,ear]+=.005*eenv*np.sin(2*np.pi*f*echo)
    # Contact-timed muted step accents (same .88 m stride and 1 m/s root).
    rng=np.random.default_rng(481)
    for onset in np.arange(.44,duration,.44):
        count=int(.10*sample_rate);idx=round(onset*sample_rate);count=min(count,n-idx)
        if count<=0:continue
        q=np.arange(count)/sample_rate
        noise=rng.normal(0,1,count)
        # A soft short scrape with a low thump; not a recorded sample.
        smoothed=np.convolve(noise,np.ones(31)/31,mode='same')
        step=(.013*np.sin(2*np.pi*82*q)*np.exp(-31*q)+.004*smoothed*np.exp(-24*q))
        stereo[idx:idx+count,0]+=step;stereo[idx:idx+count,1]+=.9*step
    # Two brief subdued chirps as the bird takes off.
    for onset,f0,f1 in ((1.50,1800,2300),(1.69,2050,2550)):
        count=int(.13*sample_rate);idx=round(onset*sample_rate)
        q=np.arange(count)/sample_rate;env=np.sin(np.pi*q/.13)**2
        phase=2*np.pi*(f0*q+(f1-f0)*q*q/(2*.13))
        chirp=.007*env*np.sin(phase)
        stereo[idx:idx+count,0]+=.65*chirp;stereo[idx:idx+count,1]+=chirp
    fade=np.minimum(np.clip(t/.65,0,1),np.clip((duration-t)/.9,0,1))
    # Leave healthy headroom while making the ambient music audible on phones.
    stereo*=fade[:,None]*4.5
    peak=float(np.max(np.abs(stereo)))
    if peak>.8:stereo*=.8/peak
    pcm=np.asarray(np.clip(stereo,-1,1)*32767,dtype='<i2')
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as w:
        w.setnchannels(2);w.setsampwidth(2);w.setframerate(sample_rate);w.writeframes(pcm.tobytes())
    return {'duration':n/sample_rate,'sample_rate':sample_rate,'peak':peak,'frames':n}
