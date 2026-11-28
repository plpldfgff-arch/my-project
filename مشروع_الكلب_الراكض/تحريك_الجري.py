#!/usr/bin/env python3
"""CPU-based 3-D rendering of a Creative Commons 3D Labrador.
Local animation and rendering; no AI inference or image-to-video model.
"""
from pathlib import Path
import json,struct,math,subprocess,time,argparse
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import moderngl
PROJECT=Path(__file__).resolve().parent
ROOT=PROJECT.parent
ASSET=PROJECT/'نموذج_لابرادور.glb'

class GLB:
 def __init__(self,fn):
  b=Path(fn).read_bytes();self.raw=b;n=struct.unpack_from('<I',b,12)[0];self.j=json.loads(b[20:20+n]);o=20+n;size,typ=struct.unpack_from('<II',b,o);self.buf=memoryview(b)[o+8:o+8+size]
  self.nodes=self.j['nodes'];self.parents={c:i for i,node in enumerate(self.nodes) for c in node.get('children',[])}
  self.local=[self.mat(x) for x in self.nodes];self.rest=self.world(self.local)
  skin=self.j['skins'][0];self.joints=skin['joints']; self.ibms=self.get(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
  p=self.j['meshes'][0]['primitives'][0]; attr=p['attributes'];self.pos=self.get(attr['POSITION']).astype('f4');self.uv=self.get(attr['TEXCOORD_0']).astype('f4');self.jidx=self.get(attr['JOINTS_0']).astype('f4');self.w=self.get(attr['WEIGHTS_0']).astype('f4');self.faces=self.get(p['indices']).ravel().astype(np.uint32)
  self.normal=self.make_normals(self.pos,self.faces)
  vi=self.j['images'][0]['bufferView'];bv=self.j['bufferViews'][vi]; img=self.buf[bv.get('byteOffset',0):bv.get('byteOffset',0)+bv['byteLength']]
  from io import BytesIO
  self.image=Image.open(BytesIO(img)).convert('RGB')
 def get(self,i):
  a=self.j['accessors'][i];v=self.j['bufferViews'][a['bufferView']];d={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']];c={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']];stride=v.get('byteStride',np.dtype(d).itemsize*c);offset=v.get('byteOffset',0)+a.get('byteOffset',0)
  return np.ndarray((a['count'],c),dtype=d,buffer=self.buf,offset=offset,strides=(stride,np.dtype(d).itemsize)).copy()
 def mat(self,nd):
  if 'matrix' in nd:return np.array(nd['matrix']).reshape(4,4).T
  r=Rotation.from_quat(nd.get('rotation',[0,0,0,1])).as_matrix(); m=np.eye(4);m[:3,:3]=r@np.diag(nd.get('scale',[1,1,1]));m[:3,3]=nd.get('translation',[0,0,0]);return m
 def world(self,local):
  out=[None]*len(local)
  def node(i):
   if out[i] is None: out[i]=(node(self.parents[i]) if i in self.parents else np.eye(4))@local[i]
   return out[i]
  for i in range(len(local)):node(i)
  return out
 def skin(self,world):return np.array([world[idx]@self.ibms[i] for i,idx in enumerate(self.joints)])
 def make_normals(self,pos,faces):
  tris=faces.reshape(-1,3);p0,p1,p2=(pos[tris[:,i]] for i in range(3)); n=np.cross(p1-p0,p2-p0)
  # Weld normal accumulation across identical positions, preserving smooth seams.
  _,inverse=np.unique(np.round(pos,5),axis=0,return_inverse=True); v=np.zeros((inverse.max()+1,3),np.float64)
  for k in range(3):np.add.at(v,inverse[tris[:,k]],n)
  v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
  return v[inverse].astype('f4')

def normalize(v):return v/np.linalg.norm(v)
def view(eye,target,up=(0,1,0)):
 eye,target,up=map(lambda x:np.array(x,dtype=float),(eye,target,up));f=normalize(target-eye);s=normalize(np.cross(f,up));u=np.cross(s,f);v=np.eye(4);v[0,:3]=s;v[1,:3]=u;v[2,:3]=-f;v[:3,3]=-v[:3,:3]@eye;return v
def orthographic(l,r,b,t,n,f):return np.array([[2/(r-l),0,0,-(r+l)/(r-l)],[0,2/(t-b),0,-(t+b)/(t-b)],[0,0,-2/(f-n),-(f+n)/(f-n)],[0,0,0,1]],dtype=float)

class Renderer:
 def __init__(self,model,w=960,h=540):
  self.model=model;self.w=w;self.h=h;self.ctx=ctx=moderngl.create_standalone_context(backend='egl');ctx.enable(moderngl.DEPTH_TEST)
  vs='''#version 330
  uniform mat4 bones[54];uniform mat4 vp;
  in vec3 position;in vec3 normal;in vec2 uv;in vec4 joint;in vec4 weight;
  out vec3 vnormal;out vec2 vuv;out vec3 vpos;
  void main(){ivec4 ji=ivec4(joint+0.5);mat4 skin=weight.x*bones[ji.x]+weight.y*bones[ji.y]+weight.z*bones[ji.z]+weight.w*bones[ji.w];
    vec4 p=skin*vec4(position,1.0);vpos=p.xyz;vnormal=normalize(mat3(skin)*normal);vuv=uv;gl_Position=vp*p;
  }'''
  fs='''#version 330
  uniform sampler2D tex;in vec3 vnormal;in vec2 vuv;in vec3 vpos;out vec4 frag;
  void main(){vec3 n=normalize(vnormal);vec3 sun=normalize(vec3(-0.8,1.7,0.7));
  float diffuse=max(dot(n,sun),0.); float sky=0.5+0.5*n.y;
  vec3 surface=texture(tex,vuv).rgb;
  vec3 light=vec3(0.54,0.57,0.57)+vec3(0.42,0.40,0.36)*diffuse+vec3(0.10,0.13,0.17)*sky;
  frag=vec4(surface*light,1.0); }'''
  self.prog=ctx.program(vertex_shader=vs,fragment_shader=fs)
  dat=np.concatenate([model.pos,model.normal,model.uv,model.jidx,model.w],axis=1).astype('f4');self.vbo=ctx.buffer(dat.tobytes());self.ibo=ctx.buffer(model.faces.tobytes());self.vao=ctx.vertex_array(self.prog,[(self.vbo,'3f 3f 2f 4f 4f','position','normal','uv','joint','weight')],index_buffer=self.ibo,index_element_size=4)
  self.tex=ctx.texture(model.image.size,3,model.image.tobytes());self.tex.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR);self.tex.build_mipmaps();self.tex.use(0);self.prog['tex']=0
  self.color=ctx.texture((w,h),4);self.resolve=ctx.framebuffer([self.color])
  self.mscolor=ctx.renderbuffer((w,h),components=4,samples=4);self.depth=ctx.depth_renderbuffer((w,h),samples=4);self.fbo=ctx.framebuffer([self.mscolor],self.depth)
  self.vp=orthographic(-4.0,4.0,-2.25,2.25,0.1,100)@view((-14,5.5,2.0),(0,1.3,0.0))
  self.prog['vp'].write(self.vp.astype('f4').T.tobytes())
 def render(self,skin):
  self.fbo.use();self.fbo.clear(0.,0.,0.,0.);self.prog['bones'].write(skin.astype('f4').transpose(0,2,1).tobytes());self.vao.render();
  self.ctx.copy_framebuffer(self.resolve,self.fbo)
  return np.frombuffer(self.resolve.read(components=4,alignment=1),dtype=np.uint8).reshape(self.h,self.w,4)[::-1].copy()

# --- IK-based hand-authored rotary gallop ---
def trans(x=0.,y=0.,z=0.):
 m=np.eye(4);m[:3,3]=[x,y,z];return m

def rotx(a):
 c,s=math.cos(a),math.sin(a);return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]],float)

def around(g,angle):
 p=g[:3,3];return trans(*p)@rotx(angle)@trans(*(-p))@g

def wrap(a):return (a+math.pi)%(2*math.pi)-math.pi

def solve_2link(H,K,A,target):
 # Positions are in model coordinates, x unchanged; the y,z plane is the gait plane.
 H=np.asarray(H);K=np.asarray(K);A=np.asarray(A);target=np.asarray(target,dtype=float).copy()
 h=H[1:];k=K[1:];a=A[1:]; q=target[1:]
 L1=np.linalg.norm(k-h); L2=np.linalg.norm(a-k);dvec=q-h; dist=np.linalg.norm(dvec);lower=abs(L1-L2)+0.00005;upper=L1+L2-0.00005;d=np.clip(dist,lower,upper)
 if dist<1e-8: dvec=np.array([-1.,0]);dist=1.
 unit=dvec/dist; q=h+unit*d;along=(L1*L1-L2*L2+d*d)/(2*d);height=math.sqrt(max(L1*L1-along*along,0));perp=np.array([-unit[1],unit[0]])
 # Retain the original elbow/knee bend direction; don't let the joint invert.
 cross=(a-h)[0]*(k-h)[1]-(a-h)[1]*(k-h)[0];sgn=1 if cross>=0 else -1
 knew=h+along*unit+sgn*height*perp
 ang=lambda v:math.atan2(v[1],v[0])
 a1=wrap(ang(knew-h)-ang(k-h));a2=wrap(ang(q-knew)-ang(a-k)-a1)
 reached=target.copy();reached[1:]=q
 return a1,a2,reached,abs(d-dist),L1,L2

def stabilize_skin(model):
 """Reduce cross-body bleed from the source rig, retain four influences per vertex.
 Removed shoulder/leg influence is returned to the nearest spine bone. No bones
 or rest geometry are stretched; weights remain non-negative and normalized.
 """
 joints=model.jidx.astype(np.int32);weights=model.w.astype(np.float64)
 n=len(joints);acc=np.zeros((n,54),dtype=np.float64)
 for k in range(4):np.add.at(acc,(np.arange(n),joints[:,k]),weights[:,k])
 x,y,z=model.pos.T
 left=[20,21,22,26,27,28,29,44,45,46,47]
 right=[23,24,25,30,31,32,33,48,49,50,51]
 # Keep same-side leg influence and remove contamination from the other leg.
 side=np.clip((x+.18)/.36,0,1);side=side*side*(3-2*side)
 ceiling=np.clip((2.18-y)/.60,0,1);ceiling=ceiling*ceiling*(3-2*ceiling)
 removed=np.zeros(n)
 for j in left:
  new=acc[:,j]*side*ceiling;removed+=acc[:,j]-new;acc[:,j]=new
 for j in right:
  new=acc[:,j]*(1-side)*ceiling;removed+=acc[:,j]-new;acc[:,j]=new
 bodyidx=np.where(z<-.8,2,np.where(z<0,3,np.where(z<.7,4,5)))
 acc[np.arange(n),bodyidx]+=removed
 # Retain biggest four weights, re-normalize.
 ids=np.argsort(acc,axis=1)[:,-4:][:,::-1];ww=np.take_along_axis(acc,ids,axis=1);ww/=np.maximum(ww.sum(1,keepdims=True),1e-12)
 model.jidx=ids.astype('f4');model.w=ww.astype('f4')

def smooth_skin_weights(model):
 # Two small graph-smoothing passes reduce isolated weight discontinuities at
 # shoulder/hip seams. Bone positions, topology and total weights stay fixed.
 from scipy.sparse import coo_matrix,diags
 ji=model.jidx.astype(np.int32);weights=model.w.astype(np.float64)
 _,inv=np.unique(np.round(model.pos,5),axis=0,return_inverse=True);n=inv.max()+1
 counts=np.bincount(inv,minlength=n);acc=np.zeros((n,54),dtype=float)
 for k in range(4):np.add.at(acc,(inv,ji[:,k]),weights[:,k])
 acc/=counts[:,None];tri=inv[model.faces.reshape(-1,3)]
 e=np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0);e=e[e[:,0]!=e[:,1]]
 rows=np.r_[e[:,0],e[:,1]];cols=np.r_[e[:,1],e[:,0]]
 adj=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n)).tocsr();deg=np.asarray(adj.sum(1)).ravel();graph=diags(1/np.maximum(deg,1))@adj
 for _ in range(2):acc=.65*acc+.35*(graph@acc)
 acc=acc[inv];ids=np.argsort(acc,axis=1)[:,-4:][:,::-1];w=np.take_along_axis(acc,ids,axis=1);w/=np.maximum(w.sum(1,keepdims=True),1e-12)
 model.jidx=ids.astype('f4');model.w=w.astype('f4')

class Gallop:
 def __init__(self,model,period=16/30,phase0=.00):
  self.m=model;self.period=period;self.phase0=phase0
  self.stance=.23;self.half=.40
  # Rotary footfall: RH -> LH -> extended aerial -> LF -> RF -> gathered aerial.
  self.legs=[('RH',40,41,57,0.00),('LH',36,37,53,0.13),('LF',30,31,55,0.52),('RF',33,34,59,0.65)]
  # Teeth/claws were marked neutral in source; bind them to the corresponding hind foot.
  for k in range(4):
   neutral=(model.jidx[:,k]==52)
   model.jidx[neutral,k]=np.where(model.pos[neutral,0]>0,44,48)
  stabilize_skin(model)
  smooth_skin_weights(model)
  self.rest_ankles={label:model.rest[foot][:3,3].copy() for label,_,_,foot,_ in self.legs}
  self.speed=2*self.half/(self.stance*self.period)
 def gait(self,phase,start,label):
  u=(phase-start)%1.; st=self.stance;half=self.half
  ankle_ground=.2235 if label in ('RH','LH') else .2295
  if u<st:
   z=half-2*half*u/st;y=ankle_ground;tilt=0.;contact=True
  else:
   p=(u-st)/(1-st);m=-2*half*(1-st)/st
   # Cubic Hermite: horizontal speed at takeoff/landing equals ground speed.
   h00=2*p**3-3*p*p+1;h10=p**3-2*p*p+p;h01=-2*p**3+3*p*p;h11=p**3-p*p
   z=h00*(-half)+h10*m+h01*half+h11*m
   y=ankle_ground+(.07 if label in ('RH','LH') else .14)*math.sin(math.pi*p)**2
   if label in ('LF','RF'):
    # Early heel peel: smooth but quick enough not to lock the elbow straight.
    def sm(a):
     a=min(1.,max(0.,a));return a*a*(3-2*a)
    y+=.12*sm(p/.10)*(1-sm((p-.17)/.18))
   tilt=.12*math.sin(math.pi*p)**2;contact=False
  return z,y,tilt,contact
 def calc_world(self,phase,debug=False):
  m=self.m;phase%=1;body_y=-.16+.055*math.cos(4*math.pi*(phase-.45));pitch=.035*math.sin(2*math.pi*(phase-.1));curve=math.cos(2*math.pi*(phase-.44))
  rotations={8:pitch,10:.025*curve,11:.025*curve,12:-.015*curve,13:-.025*curve,14:-.018*curve,43:.08*math.sin(2*math.pi*phase-.5),44:.055*math.sin(2*math.pi*phase-.8),45:.04*math.sin(2*math.pi*phase-1.1),19:.035*math.sin(2*math.pi*phase-0.4),23:.035*math.sin(2*math.pi*phase-0.5)}
  def evaluate(rot,foot_targets=None):
   out=[None]*len(m.nodes)
   def at(i):
    if out[i] is None:
     g=(at(m.parents[i]) if i in m.parents else np.eye(4))@m.local[i]
     if i==8:g=trans(0,body_y,0)@g
     if i in rot:g=around(g,rot[i])
     if foot_targets and i in foot_targets:
      target,tilt=foot_targets[i];rest=m.rest[i][:3,3];g=trans(*target)@rotx(tilt)@trans(*(-rest))@m.rest[i]
     out[i]=g
    return out[i]
   for i in range(len(out)):at(i)
   return out
  base=evaluate(rotations);targets={};info={}
  for label,up,low,foot,start in self.legs:
   H=base[up][:3,3];K=base[low][:3,3];A=(base[low]@np.linalg.inv(m.rest[low])@np.r_[self.rest_ankles[label],1])[:3]
   dz,y,tilt,contact=self.gait(phase,start,label);target=self.rest_ankles[label].copy();target[1]=y;target[2]+=dz
   a1,a2,reached,err,l1,l2=solve_2link(H,K,A,target)
   rotations[up]=a1;rotations[low]=a2;targets[foot]=(reached,tilt)
   info[label]={'target':target,'reached':reached,'error':err,'contact':contact,'angles':(a1,a2),'h':H,'k_base':K,'a_base':A,'lengths':(l1,l2)}
  world=evaluate(rotations,targets)
  return world,info,{'body_y':body_y,'pitch':pitch,'curve':curve}

class SceneRenderer(Renderer):
 def __init__(self,model,w=960,h=540):
  super().__init__(model,w,h)
  ctx=self.ctx
  vs='''#version 330
  uniform mat4 bones[54];uniform mat4 vp;
  in vec3 position;in vec4 joint;in vec4 weight;
  void main(){ivec4 j=ivec4(joint+0.5);mat4 skin=weight.x*bones[j.x]+weight.y*bones[j.y]+weight.z*bones[j.z]+weight.w*bones[j.w];
  vec4 p=skin*vec4(position,1.0);p.xyz-=max(p.y,0.0)*vec3(-0.8,1.7,0.7)/1.7;p.y=0.01;gl_Position=vp*p;}'''
  fs='''#version 330
  out vec4 color;void main(){color=vec4(1.,1.,1.,1.);}'''
  self.shadowprog=ctx.program(vertex_shader=vs,fragment_shader=fs)
  self.shadowprog['vp'].write(self.vp.astype('f4').T.tobytes())
  self.shadowvao=ctx.vertex_array(self.shadowprog,[(self.vbo,'3f 12x 8x 4f 4f','position','joint','weight')],index_buffer=self.ibo,index_element_size=4)
  self.shcolor=ctx.texture((w,h),4);self.shdepth=ctx.depth_renderbuffer((w,h));self.shfbo=ctx.framebuffer([self.shcolor],self.shdepth)
 def shadow(self,skin):
  self.shfbo.use();self.shfbo.clear(0,0,0,0);self.shadowprog['bones'].write(skin.astype('f4').transpose(0,2,1).tobytes());self.shadowvao.render();
  return np.frombuffer(self.shfbo.read(components=4,alignment=1),dtype=np.uint8).reshape(self.h,self.w,4)[::-1,:,3].copy()

class PhotoBackground:
 def __init__(self,w,h,model_speed_px):
  import cv2
  self.w=w;self.h=h;self.speed=model_speed_px
  source=cv2.imread(str(PROJECT/'خلفية_مرج.jpg'))
  source=source[460:2420,:]
  sw=round(source.shape[1]*h/source.shape[0]);src=cv2.resize(source,(sw,h),interpolation=cv2.INTER_AREA)
  # Mild defocus: the photographed backdrop is farther from the tracked dog.
  src=cv2.GaussianBlur(src,(0,0),1.6*w/960)
  self.tile=np.concatenate((src,src[:,::-1]),axis=1)
  kernel=max(3,int(round(9*w/960))|1)
  self.tile_near=cv2.blur(self.tile,(kernel,1))
  self.x=np.broadcast_to(np.arange(w,dtype=np.float32)[None,:],(h,w)).copy();self.y=np.broadcast_to(np.arange(h,dtype=np.float32)[:,None],(h,w)).copy()
  y=np.arange(h,dtype=np.float32)/h
  def smooth(v):v=np.clip(v,0,1);return v*v*(3-2*v)
  self.mask=smooth((y-.64)/.13)[:,None,None]
  self.offset=sw*.19
 def frame(self,t):
  import cv2
  # Two independently tracking photographic planes avoid the tearing/shearing
  # produced by a continuously changing speed across a single image.
  farx=np.remainder(self.x+self.offset+self.speed*t*.10,self.tile.shape[1]).astype('f4')
  nearx=np.remainder(self.x+self.offset+self.speed*t,self.tile.shape[1]).astype('f4')
  far=cv2.remap(self.tile,farx,self.y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  near=cv2.remap(self.tile_near,nearx,self.y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  return np.clip(far*(1-self.mask)+near*self.mask,0,255).astype('uint8')

def composite(bg,rgba,shadow,shadow_strength=.43):
 import cv2
 sh=cv2.GaussianBlur(shadow,(0,0),4.0*bg.shape[1]/960).astype('f4')/255
 bgf=bg.astype('f4')*(1-shadow_strength*sh[:,:,None])
 # Dog from GL is RGB; background is BGR
 dog=rgba[:,:,:3][:,:,::-1].astype('f4');alpha=rgba[:,:,3:4].astype('f4')/255
 # MSAA resolve stores edges premultiplied against transparent black.
 return np.clip(bgf*(1-alpha)+dog,0,255).astype('uint8')


def add_grass_specks(image,t,gallop,renderer):
 """Short-lived pieces kicked up by the two hind feet; no fixed sparkles."""
 import cv2
 phase0=.40
 clock=t/gallop.period+phase0
 layer=image.copy();found=False
 for label,up,low,foot,start in gallop.legs:
  if label not in ('RH','LH'):continue
  takeoff=start+gallop.stance
  cycle=math.floor(clock-takeoff)
  age=(clock-takeoff-cycle)*gallop.period
  if not (0<=age<.28):continue
  rng=np.random.default_rng((cycle+10000)*29+(1 if label=='RH' else 7))
  for k in range(5):
   dt=age-k*.012
   if dt<0 or dt>.24:continue
   footpos=gallop.rest_ankles[label]; dx=float(rng.uniform(-.08,.08)); dz=float(rng.uniform(-.04,.04)); upv=float(rng.uniform(.65,1.3));
   point=np.array([footpos[0]+dx,max(.015,.035+upv*dt-3.0*dt*dt),footpos[2]-gallop.half+dz-gallop.speed*dt-.22*dt,1.])
   p=renderer.vp@point; px=int((p[0]+1)*renderer.w/2);py=int((1-p[1])*renderer.h/2)
   if 0<=px<renderer.w and 0<=py<renderer.h:
    col=(int(rng.integers(52,84)),int(rng.integers(94,132)),int(rng.integers(106,145)))
    radius=1 if k%3 else max(1,round(renderer.w/960))
    cv2.circle(layer,(px,py),radius,col,-1,cv2.LINE_AA);found=True
 if found:cv2.addWeighted(layer,.65,image,.35,0,dst=image)
 return image


def run():
 import argparse,cv2,imageio_ffmpeg,os
 p=argparse.ArgumentParser(description='Render a locally-authored 3D dog gallop.')
 p.add_argument('--width',type=int,default=1280);p.add_argument('--height',type=int,default=720)
 p.add_argument('--fps',type=int,default=30);p.add_argument('--seconds',type=float,default=6.4)
 p.add_argument('--out',type=Path,default=ROOT/'ركض_الكلب.mp4')
 p.add_argument('--still',type=Path,default=ROOT/'صورة_كلب_راكض.png')
 args=p.parse_args();assert args.width%2==0 and args.height%2==0
 cv2.setNumThreads(2)
 model=GLB(ASSET);gallop=Gallop(model);renderer=SceneRenderer(model,args.width,args.height)
 bg=PhotoBackground(args.width,args.height,gallop.speed*renderer.vp[0,2]*args.width/2)
 count=round(args.fps*args.seconds);fps=args.fps
 ff=imageio_ffmpeg.get_ffmpeg_exe()
 cmd=[ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','bgr24',
      '-s',f'{args.width}x{args.height}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264',
      '-preset','medium','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(args.out)]
 process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
 phase0=.40;started=time.time()
 try:
  for i in range(count):
   t=i/fps;phase=(phase0+t/gallop.period)%1
   world,info,_=gallop.calc_world(phase);skin=model.skin(world)
   shot=bg.frame(t);shadow=renderer.shadow(skin);dog=renderer.render(skin)
   # Specks are composited behind the animal after the ground shadow.
   sh=cv2.GaussianBlur(shadow,(0,0),4.0*args.width/960).astype('f4')/255
   shot=np.clip(shot.astype('f4')*(1-.43*sh[:,:,None]),0,255).astype('uint8')
   add_grass_specks(shot,t,gallop,renderer)
   alpha=dog[:,:,3:4].astype('f4')/255
   shot=np.clip(shot.astype('f4')*(1-alpha)+dog[:,:,:3][:,:,::-1].astype('f4'),0,255).astype('uint8')
   if i==0:
    if not cv2.imwrite(str(args.still),shot):raise RuntimeError('Could not write still')
   process.stdin.write(shot.tobytes())
   if i%30==0 or i==count-1:print(f'frame {i+1}/{count}; {time.time()-started:.1f}s elapsed',flush=True)
  process.stdin.close();message=process.stderr.read();status=process.wait()
  if status:raise RuntimeError('ffmpeg failed '+message.decode('utf-8','replace'))
 except BaseException:
  process.kill();process.wait();raise
 print('Saved',args.out,'and',args.still,flush=True)

if __name__=='__main__':run()
