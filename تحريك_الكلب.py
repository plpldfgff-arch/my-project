#!/usr/bin/env python3
"""Local 2D photo animation: grounded resting dog, no generative model.
Input is the edited still created from Barnabas Davoti's photo (Pexels 13701758).
Head roll, breathing, ear/tongue micro-motion, tail motion and eye blinks
are local image warps. This is not 3D.
"""
import os, sys, math, argparse, subprocess
from pathlib import Path
import cv2
import numpy as np
import imageio_ffmpeg

ROOT = Path('/home/user')
INPUT = ROOT / 'صورة_الكلب.png'
OUTPUT = ROOT / 'فيديو_الكلب.mp4'
S = 4.0/3.0
CROP_Y = 67
W, H = 1280, 720
FPS, DURATION = 24, 10.0
cv2.setNumThreads(3)


def smooth(x):
    x=np.clip(x, 0, 1)
    return x*x*(3-2*x)

def band(x, a, b, c, d):
    return smooth((x-a)/(b-a)) * (1-smooth((x-c)/(d-c)))

def env(t,a,b,c,d):
    return float(smooth((t-a)/(b-a)) * (1-smooth((t-c)/(d-c))))

def kcurve(t, times, values):
    if t<=times[0]: return values[0]
    if t>=times[-1]: return values[-1]
    i=int(np.searchsorted(times,t)-1)
    f=float(smooth((t-times[i])/(times[i+1]-times[i])))
    return values[i]*(1-f)+values[i+1]*f

def bell(t, center, half):
    v = max(0.0,1.0-abs(t-center)/half)
    return v*v*(3-2*v)

def pxy(x,y):
    return (int(round(x*S)),int(round(y*S-CROP_Y)))

class Animator:
    def __init__(self):
        self.base=cv2.imread(str(INPUT),cv2.IMREAD_COLOR)
        if self.base is None or self.base.shape[:2]!=(H,W):
            raise ValueError('Need the 1280x720 still photo: '+str(INPUT))
        xx=np.arange(W,dtype=np.float32)[None,:]/S
        yy=(np.arange(H,dtype=np.float32)[:,None]+CROP_Y)/S
        self.x=np.broadcast_to(xx,(H,W)).copy()
        self.y=np.broadcast_to(yy,(H,W)).copy()
        self.Xpix=self.x*S
        self.Ypix=self.y*S-CROP_Y
        x,y=self.x,self.y
        # Head is rigid through the skull, fading into neck and surrounding pixels.
        self.head=(band(x,493,538,740,790)*band(y,62,101,317,391)).astype('float32')
        self.hx=(x-630)*self.head; self.hy=(y-350)*self.head
        # Tail flex decreases toward the base; the grass immediately adjacent also
        # deforms slightly to avoid seams. This is a limitation of a single image.
        cy=264-0.055*(x-42)
        tail_y=band(y-cy,-65,-30,30,65)
        tail_x=band(x,5,40,224,255)
        factor=np.clip((242-x)/200,0,1)
        self.tail=(tail_x*tail_y*factor).astype('float32')
        self.breathe=np.exp(-((x-380)/175)**4-((y-250)/150)**4).astype('float32')
        self.by=(y-275)/100*self.breathe
        self.bx=(x-380)/160*self.breathe
        # Gentle fur/ear flutter: random smooth displacement, confined mostly to fur.
        rng=np.random.default_rng(62482)
        def field():
            a=rng.normal(size=(75,135)).astype(np.float32)
            a=cv2.GaussianBlur(a,(0,0),2.0)
            a=cv2.resize(a,(W,H),interpolation=cv2.INTER_CUBIC)
            a-=a.mean(); a/=max(a.std(),1e-6)
            return np.clip(a,-2,2).astype('float32')
        fur=band(x,225,270,500,548)*band(y,147,178,365,400)
        self.furx=field()*fur; self.fury=field()*fur
        self.earL=np.exp(-((x-550)/26)**2-((y-185)/55)**2).astype('float32')
        self.earR=np.exp(-((x-725)/26)**2-((y-183)/55)**2).astype('float32')
        self.tongue=np.exp(-((x-635)/23)**4-((y-308)/22)**4).astype('float32')
        # Photo-derived eyelids: compress each original eye vertically while
        # extending the surrounding fur. No painted lines or synthetic eyes.
        self.eye_data=[]
        for xa,xb,y0,yt,yb,y1,close0,close1,xlo0,xlo1,xhi0,xhi1 in [
            (572,620,164,181,200,214,194,195,576,583,609,617),
            (640,695,161,177,197,211,190,191,644,652,680,690)]:
            ix0,iy0=pxy(xa,y0); ix1,iy1=pxy(xb,y1)
            xs=np.arange(ix0,ix1,dtype=np.float32)/S
            ys=(np.arange(iy0,iy1,dtype=np.float32)+CROP_Y)/S
            xwt=band(xs,xlo0,xlo1,xhi0,xhi1).astype(np.float32)
            xmap=np.broadcast_to(np.arange(ix1-ix0,dtype=np.float32)[None,:],(iy1-iy0,ix1-ix0)).copy()
            self.eye_data.append((ix0,iy0,ix1,iy1,xs,ys,xwt,xmap,y0,yt,yb,y1,close0,close1))
        # Spawn, travel and fade rather than fixed glitter. Sparse and unobtrusive.
        prng=np.random.default_rng(84324)
        self.particles=[]
        for j in range(45):
            self.particles.append((prng.uniform(0.15,DURATION-.5),prng.uniform(.8,2.1),
                prng.uniform(50,W-50),prng.uniform(25,H-100),
                prng.uniform(8,22),prng.uniform(-12,-3),prng.uniform(.6,1.5),prng.uniform(.05,.15)))
        # A few precomputed zero-mean fine sensor-grain patterns.
        grng=np.random.default_rng(960)
        self.grains=[grng.integers(-1,2,size=(H,W),dtype=np.int8) for _ in range(12)]

    def frame(self,t):
        x,y=self.x,self.y
        times=[0,.6,1.8,2.8,3.6,4.5,5.4,6.3,7.1,8.2,9.5,10]
        angs=[0,0,3.4,6.5,6.5,3.2,-1.0,-5.0,-5.0,-1.8,0,0]
        dxs =[0,0,3,8,8,4,-1,-5.5,-5.5,-2,0,0]
        dys =[0,0,-1,-3,-3,-2,.7,1.7,1.7,.5,0,0]
        theta=math.radians(kcurve(t,times,angs)); c=math.cos(theta)-1.; s=math.sin(theta)
        dxf=c*self.hx-s*self.hy+kcurve(t,times,dxs)*self.head
        dyf=s*self.hx+c*self.hy+kcurve(t,times,dys)*self.head
        # Slow respiratory expansion, concentrated on ribcage; paws stay planted.
        breath=math.sin(2*math.pi*t/2.9)
        dxf += .9*breath*self.bx
        dyf += 1.8*breath*self.by
        # Low-amplitude fur and ears lag behind the larger movement.
        onset=float(smooth(t/.8))
        dxf += .38*onset*math.sin(2.0*t)*self.furx
        dyf += .48*onset*math.sin(1.7*t)*self.fury
        dyf += onset*(.8*math.sin(2.0*t)*self.earL + .7*math.sin(2.15*t+.7)*self.earR)
        dyf += onset*1.35*math.sin(2*math.pi*t/1.05)*self.tongue
        # Wagging decays and stops, rather than looping for the entire clip.
        ta=env(t,.9,1.6,6.4,7.4)
        wag=ta*(12.0*math.sin(2*math.pi*1.10*(t-1.0))+2.0*math.sin(2*math.pi*1.7*(t-1.0)))
        dyf += wag*self.tail
        mapx=(self.Xpix-S*dxf).astype('float32')
        mapy=(self.Ypix-S*dyf).astype('float32')
        blink=max(bell(t,1.72,.14),bell(t,4.75,.14),bell(t,8.4,.16))
        source=self.base
        if blink>0.001:
            source=self.base.copy()
            for ix0,iy0,ix1,iy1,xs,ys,xwt,xmap,y0,yt,yb,y1,close0,close1 in self.eye_data:
                # A closed lid follows a shallow arc, not a flat line.
                eye_cx=(xs[0]+xs[-1])*.5; eye_r=(xs[-1]-xs[0])*.31
                edge=np.clip(((xs-eye_cx)/eye_r)**2,0,1)
                curve=-3.0*edge*blink
                top=(yt+(close0-yt)*blink+curve)[None,:]
                bottom=(yb+(close1-yb)*blink+curve)[None,:]
                Y=ys[:,None]
                mapped=np.where(Y<=top,
                    y0+(Y-y0)*(yt-y0)/(top-y0),
                    np.where(Y<=bottom,
                        yt+(Y-top)*(yb-yt)/np.maximum(bottom-top,0.01),
                        yb+(Y-bottom)*(y1-yb)/(y1-bottom)))
                dst_y=(Y+(mapped-Y)*xwt[None,:])*S-CROP_Y-iy0
                patch=self.base[iy0:iy1,ix0:ix1]
                source[iy0:iy1,ix0:ix1]=cv2.remap(patch,xmap,dst_y.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        frame=cv2.remap(source,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        # Subtle particles with independent birth, movement and fade-out.
        for st,dur,px,py,vx,vy,rad,op in self.particles:
            age=t-st
            if not (0<age<dur): continue
            fade=math.sin(math.pi*age/dur)**2
            px1=px+vx*age+3*math.sin(age*2.1+st)
            py1=py+vy*age
            x0=max(0,int(px1)-5); x1=min(W,int(px1)+6)
            y0=max(0,int(py1)-5); y1=min(H,int(py1)+6)
            if x1<=x0 or y1<=y0: continue
            gx=np.arange(x0,x1,dtype=np.float32)[None,:]-px1
            gy=np.arange(y0,y1,dtype=np.float32)[:,None]-py1
            alpha=(op*fade*np.exp(-(gx*gx+gy*gy)/(2*max(.7,rad)**2)))[...,None]
            patch=frame[y0:y1,x0:x1].astype(np.float32)
            frame[y0:y1,x0:x1]=np.clip(patch*(1-alpha)+np.array([185,211,225],np.float32)*alpha,0,255).astype(np.uint8)
        if t>0:
            # Fine stochastic luminance grain, not static noise.
            g=self.grains[int(t*FPS)%len(self.grains)]
            # int16 prevents clipping at extrema; amplitude <= one digital level.
            frame=np.clip(frame.astype(np.int16)+g[...,None],0,255).astype(np.uint8)
        return frame

def make_samples(a):
    p=ROOT/'dog_work'; p.mkdir(exist_ok=True)
    tt=[0,1.0,1.72,2.6,3.4,4.75,5.7,6.6,7.5,8.4,9.6]
    thumbs=[]
    for t in tt:
        f=a.frame(t)
        cv2.imwrite(str(p/f'frame_{t:.2f}.jpg'),f,[cv2.IMWRITE_JPEG_QUALITY,96])
        v=cv2.resize(f,(480,270),interpolation=cv2.INTER_AREA)
        cv2.rectangle(v,(0,0),(115,24),(15,15,15),-1)
        cv2.putText(v,f'{t:.2f} s',(8,17),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        thumbs.append(v)
    while len(thumbs)%3: thumbs.append(np.full((270,480,3),24,np.uint8))
    contact=np.vstack([np.hstack(thumbs[i:i+3]) for i in range(0,len(thumbs),3)])
    cv2.imwrite(str(p/'contact.jpg'),contact,[cv2.IMWRITE_JPEG_QUALITY,95])
    for t in [0,1.72,2.6,6.6]:
        f=a.frame(t)
        cv2.imwrite(str(p/f'face_{t:.2f}.jpg'),f[55:390,690:1000],[cv2.IMWRITE_JPEG_QUALITY,97])
    print('Samples saved to',p,flush=True)

def make_video(a):
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-vcodec','rawvideo',
         '-s',f'{W}x{H}','-pix_fmt','bgr24','-r',str(FPS),'-i','-','-an',
         '-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p',
         '-movflags','+faststart',str(OUTPUT)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for i in range(int(FPS*DURATION)):
            f=a.frame(i/FPS); proc.stdin.write(f.tobytes())
            if i%48==0: print(f'frame {i}/{int(FPS*DURATION)}',flush=True)
        proc.stdin.close()
        err=proc.stderr.read().decode('utf-8','replace')
        code=proc.wait()
        if code: raise RuntimeError(err)
        print('Saved',OUTPUT,'bytes',OUTPUT.stat().st_size,flush=True)
    except BaseException:
        proc.kill(); raise

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--samples',action='store_true'); args=ap.parse_args()
    a=Animator()
    make_samples(a) if args.samples else make_video(a)
