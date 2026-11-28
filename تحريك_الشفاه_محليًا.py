#!/usr/bin/env python3
"""Local silent lip-motion study from the user's prior clear photograph.

No network, generative model, invented audio or lip-sync is used. The mouth
interior is a small, estimated shaded gap based on the original lip seam; no
claim is made that the hidden teeth or mouth geometry were recovered.
"""
from pathlib import Path
import math, argparse, subprocess
import cv2
import numpy as np
from scipy.signal import savgol_filter
import imageio_ffmpeg

ROOT=Path('/home/user')
INPUT=ROOT/'النسخة_الأصلية_الواضحة.png'
OUTPUT=ROOT/'حركة_الشفاه_الصامتة.mp4'
SAMPLES=ROOT/'portrait_test'
W=H=1254
FPS=24
DURATION=8.0
cv2.setNumThreads(3)

def smooth(a):
    v=np.clip(a,0,1)
    return v*v*(3-2*v)
def band(a,l0,l1,r0,r1):
    return smooth((a-l0)/(l1-l0))*(1-smooth((a-r0)/(r1-r0)))
def curve(t,times,values):
    if t<=times[0]:return values[0]
    if t>=times[-1]:return values[-1]
    i=int(np.searchsorted(times,t)-1)
    u=float(smooth((t-times[i])/(times[i+1]-times[i])))
    return values[i]*(1-u)+values[i+1]*u
def blink_at(t,c,half):
    u=max(0.,1-abs(t-c)/half)
    return u*u*(3-2*u)

class PortraitMotion:
    def __init__(self):
        self.base=cv2.imread(str(INPUT))
        if self.base is None or self.base.shape!=(H,W,3):
            raise ValueError('Missing 1254x1254 photograph: '+str(INPUT))
        gray=cv2.cvtColor(self.base,cv2.COLOR_BGR2GRAY)
        # Mouth seam: follow the original closed-lip shading near a manual guide.
        self.mx0,self.mx1,self.my0,self.my1=510,790,365,580
        y,x=np.mgrid[self.my0:self.my1,self.mx0:self.mx1].astype(np.float32)
        self.MX=x;self.MY=y
        seamx=np.arange(582,713); seamy=[]
        for px in seamx:
            prediction=439+.225*(px-647)
            yy=np.arange(int(prediction)-5,int(prediction)+6)
            values=gray[yy[:,None],np.arange(px-2,px+3)[None,:]].mean(axis=1)
            seamy.append(yy[np.argmin(values)])
        seamy=savgol_filter(np.array(seamy,dtype=np.float32),17,2)
        self.seam=np.interp(x[0],seamx,seamy,left=seamy[0],right=seamy[-1])[None,:].astype(np.float32)
        u=np.clip((x-586)/(708-586),0,1)
        self.mouthshape=(np.maximum(0,np.sin(np.pi*u))**.8*((x>=586)&(x<=708))).astype(np.float32)
        self.jawweight=band(x,515,585,710,780).astype(np.float32)
        self.horizontal_mask=np.exp(-((x-647)/82)**4-((y-440)/54)**4).astype(np.float32)
        self.mouth_patch=self.base[self.my0:self.my1,self.mx0:self.mx1]
        cols=np.empty((1,self.mx1-self.mx0,3),dtype=np.float32)
        for i,px in enumerate(range(self.mx0,self.mx1)):
            z=np.clip(px,586,708); sy=int(round(np.interp(z,seamx,seamy)))
            cols[0,i]=self.base[sy,z].astype(np.float32)*.60+np.array([6,10,30],np.float32)*.40
        # A softened shade for the unseen mouth interior; it is not real teeth.
        self.inner=cv2.GaussianBlur(cols,(0,0),5)
        # Fast original-pixel eyelid compression. Coordinates are estimates in this photograph.
        self.eye_configs=[(560,675,215,325,621,276,.30, -49,-13,15,45,7,9,566,582,655,669),
                          (700,835,248,357,760,308,.17, -49,-13,15,45,7,9,704,718,815,830)]
        self.eye_grids=[]
        for c in self.eye_configs:
            ix0,ix1,iy0,iy1,*_=c
            Y,X=np.mgrid[iy0:iy1,ix0:ix1].astype(np.float32)
            self.eye_grids.append((Y,X))
        # Very small head roll about the neck; transitions blend through hair and neck.
        yy=np.arange(H,dtype=np.float32)[:,None]
        xx=np.arange(W,dtype=np.float32)[None,:]
        self.X=np.broadcast_to(xx,(H,W)).copy(); self.Y=np.broadcast_to(yy,(H,W)).copy()
        self.head=(band(self.X,220,440,970,1130)*(1-smooth((self.Y-545)/180))).astype(np.float32)
        self.hx=(self.X-640)*self.head;self.hy=(self.Y-660)*self.head
        self.chest=(band(self.X,120,330,960,1170)*band(self.Y,540,710,1080,1254)).astype(np.float32)
        hsv=cv2.cvtColor(self.base,cv2.COLOR_BGR2HSV)
        # Tiny movement only within hair-colored regions outside the face.
        hair=cv2.inRange(hsv,np.array([5,45,15]),np.array([30,255,195])).astype(np.float32)/255.
        left=band(self.X,45,150,415,545)*band(self.Y,300,440,920,1160)
        right=band(self.X,850,930,1035,1110)*band(self.Y,180,300,620,820)
        self.hair=cv2.GaussianBlur(hair*np.maximum(left,right),(0,0),7).astype(np.float32)
        # A few short-lived, faint background motes; not a substitute for movement.
        rng=np.random.default_rng(801)
        self.dust=[]
        for j in range(18):
            st=rng.uniform(.3,7.3); duration=rng.uniform(.7,1.7)
            px=rng.choice([rng.uniform(40,260),rng.uniform(1080,1210)])
            py=rng.uniform(90,1080)
            self.dust.append((st,duration,px,py,rng.uniform(-10,10),rng.uniform(-10,-3),rng.uniform(.7,1.4),rng.uniform(.035,.09)))
        self.grain=[rng.integers(-1,2,size=(H,W),dtype=np.int8) for i in range(7)]

    def mouth(self,frame,opening,width):
        x,y=self.MX,self.MY; seam=self.seam; m=self.mouthshape
        jaw=opening*6.5
        low=smooth((y-seam+1)/max(3.,jaw+2))*(1-smooth((y-seam-50)/90))
        mandible=self.jawweight*smooth((y-seam-10)/25)*(1-smooth((y-seam-85)/65))
        upper=smooth((seam-y+1)/5)*(1-smooth((seam-y-20)/40))
        dy=jaw*(m*low+.18*mandible-.12*m*upper)
        warped=cv2.remap(self.mouth_patch,(x-self.mx0).astype(np.float32),
            (y-self.my0-dy).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
        if jaw>.01:
            top=seam-.30*m*jaw;bottom=seam+m*jaw
            alpha=smooth((y-top+.4)/1.4)*smooth((bottom-y+.4)/1.4)*m*min(1.,jaw/2.)
            warped=np.clip(warped.astype(np.float32)*(1-alpha[...,None])+self.inner*alpha[...,None],0,255).astype(np.uint8)
        if abs(width)>.01:
            dx=width*(x-647)/62*self.horizontal_mask
            warped=cv2.remap(warped,(x-self.mx0-dx).astype(np.float32),
                (y-self.my0).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
        frame[self.my0:self.my1,self.mx0:self.mx1]=warped

    def eyes(self,frame,amount):
        if amount<.001:return
        for config,(Y,X) in zip(self.eye_configs,self.eye_grids):
            ix0,ix1,iy0,iy1,cx,cy,slope,y0,yt,yb,y1,close0,close1,xlo0,xlo1,xhi0,xhi1=config
            base=cy+slope*(X-cx);v=Y-base
            mx=band(X,xlo0,xlo1,xhi0,xhi1)
            edge=np.clip(((X-cx)/((xhi0-xlo1)/2))**2,0,1)
            tilt=-2*edge*amount
            top=yt+(close0-yt)*amount+tilt;bottom=yb+(close1-yb)*amount+tilt
            vm=np.where(v<=top,y0+(v-y0)*(yt-y0)/(top-y0),
                np.where(v<=bottom,yt+(v-top)*(yb-yt)/np.maximum(bottom-top,.01),
                         yb+(v-bottom)*(y1-yb)/(y1-bottom)))
            vm=np.where((v>y0)&(v<y1),vm,v)
            sy=(base+v+(vm-v)*mx-iy0).astype(np.float32)
            sx=(X-ix0).astype(np.float32)
            frame[iy0:iy1,ix0:ix1]=cv2.remap(self.base[iy0:iy1,ix0:ix1],sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)

    def frame(self,t):
        # No words were supplied; this is only a silent illustrative movement.
        keys=[0,.50,.80,1.05,1.30,1.50,1.72,1.95,2.25,2.55,2.85,3.15,3.45,3.75,4.05,4.30,4.65,4.90,5.15,5.40,5.70,6.00,6.25,6.55,6.90,7.50,8]
        vals=[0,0,.25,.90,.35,.05,.55,.18,0,.15,.75,.25,.55,.05,.40,.70,.25,0,.42,.80,.35,.10,.60,.15,0,0,0]
        opening=curve(t,keys,vals)
        width=curve(t,[0,.5,1.05,1.50,2.25,2.85,3.3,3.75,4.30,4.90,5.4,5.85,6.25,6.90,7.5,8],
                       [0,0,-1.3,.6,0,-1.6,.5,0,-1.0,0,-1.2,.5,-.8,0,0,0])
        img=self.base.copy()
        self.mouth(img,opening,width)
        blink=max(blink_at(t,1.82,.115),blink_at(t,5.28,.125))
        self.eyes(img,blink)
        # Fraction-of-a-degree head movement is deliberately restrained.
        a=math.radians(.48*math.sin(2*math.pi*t/7.4))
        c=math.cos(a)-1.;s=math.sin(a)
        dx=c*self.hx-s*self.hy+1.2*math.sin(2*math.pi*t/6.8)*self.head
        dy=s*self.hx+c*self.hy-1.15*math.sin(2*math.pi*t/3.3)*self.chest
        dx+=.65*math.sin(2*math.pi*t/4.5)*self.hair
        dy+=.30*math.sin(2*math.pi*t/3.7)*self.hair
        out=cv2.remap(img,(self.X-dx).astype(np.float32),(self.Y-dy).astype(np.float32),
                      cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        for st,dur,px,py,vx,vy,rad,op in self.dust:
            age=t-st
            if not (0<age<dur):continue
            fade=math.sin(math.pi*age/dur)**2
            px1=px+vx*age;py1=py+vy*age
            x0=max(0,int(px1)-4);x1=min(W,int(px1)+5);y0=max(0,int(py1)-4);y1=min(H,int(py1)+5)
            if x1<=x0 or y1<=y0:continue
            gx=np.arange(x0,x1,dtype=np.float32)[None,:]-px1
            gy=np.arange(y0,y1,dtype=np.float32)[:,None]-py1
            alpha=(op*fade*np.exp(-(gx*gx+gy*gy)/(2*rad*rad)))[...,None]
            p=out[y0:y1,x0:x1].astype(np.float32)
            out[y0:y1,x0:x1]=np.clip(p*(1-alpha)+np.array([175,190,215],np.float32)*alpha,0,255).astype(np.uint8)
        if t>0:
            grain=self.grain[int(t*FPS)%len(self.grain)]
            out=np.clip(out.astype(np.int16)+grain[...,None],0,255).astype(np.uint8)
        return out

def samples(a):
    SAMPLES.mkdir(exist_ok=True)
    tlist=[0,.8,1.05,1.50,1.82,2.25,2.85,3.45,4.30,4.90,5.28,5.40,6.25,7.50]
    cards=[];face=[]
    for t in tlist:
        im=a.frame(t)
        cv2.imwrite(str(SAMPLES/f'frame_{t:.2f}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,96])
        thumb=cv2.resize(im,(314,314),interpolation=cv2.INTER_AREA)
        cv2.rectangle(thumb,(0,0),(94,23),(20,20,20),-1)
        cv2.putText(thumb,f'{t:.2f} s',(7,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
        cards.append(thumb)
        crop=im[380:495,565:730]
        crop=cv2.resize(crop,(495,345),interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(crop,(0,0),(94,23),(20,20,20),-1)
        cv2.putText(crop,f'{t:.2f} s',(7,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
        face.append(crop)
    while len(cards)%4:cards.append(np.zeros_like(cards[0]))
    while len(face)%3:face.append(np.zeros_like(face[0]))
    cv2.imwrite(str(SAMPLES/'all_frames.jpg'),np.vstack([np.hstack(cards[i:i+4]) for i in range(0,len(cards),4)]),[cv2.IMWRITE_JPEG_QUALITY,95])
    cv2.imwrite(str(SAMPLES/'mouth_frames.jpg'),np.vstack([np.hstack(face[i:i+3]) for i in range(0,len(face),3)]),[cv2.IMWRITE_JPEG_QUALITY,96])
    print('Saved samples',SAMPLES)

def video(a):
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-vcodec','rawvideo',
         '-s',f'{W}x{H}','-pix_fmt','bgr24','-r',str(FPS),'-i','-','-an',
         '-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p',
         '-movflags','+faststart',str(OUTPUT)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for i in range(round(DURATION*FPS)):
            p.stdin.write(a.frame(i/FPS).tobytes())
            if i%48==0:print(f'frame {i}/{round(DURATION*FPS)}',flush=True)
        p.stdin.close();err=p.stderr.read().decode('utf-8','replace');rc=p.wait()
        if rc:raise RuntimeError(err)
        print('Saved',OUTPUT,OUTPUT.stat().st_size,'bytes',flush=True)
    except BaseException:
        p.kill();raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--samples',action='store_true');args=p.parse_args()
    a=PortraitMotion(); samples(a) if args.samples else video(a)
