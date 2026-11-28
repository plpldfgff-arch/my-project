#!/usr/bin/env python3
"""A hand-built, local 2.5D/3D animation experiment based on one photograph.
No generative model is used. The unseen surfaces and hand are artistic estimates.
"""
import os, math, sys, time, subprocess
from pathlib import Path
import numpy as np
import cv2

SRC='/home/user/uploads/waqCBNCfN2G2aZLpm3ysvhwwNfjFaNsmFbr2Nqpr_no.png'
ROOT=Path('/home/user')
PRE=ROOT/'preview_frames'/'local_reconstruction'
PRE.mkdir(parents=True, exist_ok=True)
SZ=720
im=cv2.resize(cv2.imread(SRC,cv2.IMREAD_COLOR),(SZ,SZ),interpolation=cv2.INTER_AREA)
if im is None: raise RuntimeError('input image not found')

# A deliberately broad silhouette, refined locally by GrabCut. The photograph
# has a near-neutral background but black hair, so a colour threshold alone
# would erase hair.
outline=np.array([
 (400,11),(370,13),(340,22),(310,42),(292,61),(275,91),(262,118),
 (248,149),(235,168),(225,190),(221,220),(214,244),(206,268),
 (190,288),(170,307),(143,322),(119,336),(98,354),(78,375),
 (60,399),(47,427),(37,455),(27,492),(24,530),(27,559),(32,585),
 (24,616),(13,653),(4,692),(4,719),
 (692,719),(690,672),(683,619),(680,576),(673,532),(663,493),(648,469),
 (630,449),(609,435),(586,425),(575,414),(590,392),(598,375),(596,352),
 (587,330),(577,305),(574,278),(573,245),(572,211),(568,176),(563,140),
 (557,107),(549,80),(537,57),(520,37),(499,25),(475,17),(449,11)
],np.int32)
polygon=np.zeros((SZ,SZ),np.uint8);cv2.fillPoly(polygon,[outline],255)
# A small safety ring around the manually drawn outline.
outer=cv2.dilate(polygon,np.ones((23,23),np.uint8))
mask=np.full((SZ,SZ),cv2.GC_BGD,np.uint8)
mask[outer>0]=cv2.GC_PR_BGD
mask[polygon>0]=cv2.GC_PR_FGD
# Reliable foreground points/regions, not the entire polygon.
cv2.ellipse(mask,(402,205),(94,142),-7,0,360,int(cv2.GC_FGD),-1)
cv2.rectangle(mask,(240,450),(615,719),int(cv2.GC_FGD),-1)
cv2.ellipse(mask,(165,465),(68,130),38,0,360,int(cv2.GC_FGD),-1)
cv2.ellipse(mask,(540,320),(24,62),-11,0,360,int(cv2.GC_FGD),-1)
bgd=np.zeros((1,65),np.float64); fgd=np.zeros((1,65),np.float64)
cv2.grabCut(im,mask,None,bgd,fgd,5,cv2.GC_INIT_WITH_MASK)
fg=np.where((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD),255,0).astype('uint8')
# Fill little holes within the photographed subject. Preserve a feathered edge.
fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
num,labels,stats,cent=cv2.connectedComponentsWithStats(fg,8)
if num>1:
 main=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);fg=(labels==main).astype('uint8')*255
fg_soft=cv2.GaussianBlur(fg,(0,0),0.8)
cv2.imwrite(str(PRE/'mask.png'),fg_soft)
vis=(im.astype(float)*.6+np.dstack([np.zeros_like(fg),fg,np.zeros_like(fg)])*.4).clip(0,255).astype('uint8')
cv2.imwrite(str(PRE/'mask_visual.jpg'),vis)

# Silhouette cross-sections; the ellipsoid is a deliberate approximation.
L=np.zeros(SZ,np.float32);R=np.zeros(SZ,np.float32)
last=(360,360)
for y in range(SZ):
 xs=np.flatnonzero(fg_soft[y]>80)
 if len(xs)>1: last=(float(xs[0]),float(xs[-1]))
 L[y],R[y]=last
# Do not invent a skull above the top of the photograph.
valid_y=np.flatnonzero(np.any(fg>0,axis=1)); Y_START=int(valid_y[0]) if len(valid_y) else 14
L=cv2.GaussianBlur(L[:,None],(1,0),2).ravel();R=cv2.GaussianBlur(R[:,None],(1,0),2).ravel()

# Fit a smooth charcoal background to the known background pixels.
yy,xx=np.indices((SZ,SZ),dtype=np.float32);xn=(xx-SZ/2)/SZ;yn=(yy-SZ/2)/SZ
outside=(fg==0)&(cv2.dilate(fg,np.ones((31,31),np.uint8))==0)
take=outside & ((xx.astype(int)%7==0)&(yy.astype(int)%7==0))
X=np.stack([np.ones(take.sum()),xn[take],yn[take],xn[take]**2,xn[take]*yn[take],yn[take]**2],axis=1)
allX=np.stack([np.ones_like(xn),xn,yn,xn*xn,xn*yn,yn*yn],axis=-1)
background=np.empty_like(im,dtype=np.float32)
for c in range(3):
 beta=np.linalg.lstsq(X,im[:,:,c][take],rcond=None)[0]
 background[:,:,c]=np.einsum('ijk,k->ij',allX,beta)
rng=np.random.default_rng(991)
noise=rng.normal(0,0.9,(SZ,SZ)).astype('float32')
background=np.clip(background+noise[:,:,None],0,255).astype('uint8')
cv2.imwrite(str(PRE/'background.jpg'),background)

# Construct an estimated reverse texture, using only patches from the original
# image and smooth pixel warps. This is NOT evidence of the actual back.
def triangle(v,period):
 z=np.mod(v,2*period);return np.where(z<=period,z,2*period-z)
def sample_crop(src,x0,y0,w,h,mx,my):
 patch=src[y0:y0+h,x0:x0+w]
 return cv2.remap(patch,np.asarray(mx,dtype=np.float32),np.asarray(my,dtype=np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
# Photographed hair patches are overlap-blended into broad, continuous locks.
# Unlike mirrored tiling, this avoids kaleidoscope-shaped seams in the texture.
hair=np.zeros((SZ,SZ,3),np.float32);weight=np.zeros((SZ,SZ),np.float32)
hrng=np.random.default_rng(555)
source_patches=[im[200:387,235:278],im[90:225,496:543],im[100:230,505:545]]
for j in range(-2,19):
 patch=source_patches[j%len(source_patches)]
 bw=int(hrng.integers(68,100)); bh=int(hrng.integers(390,540))
 tile=cv2.resize(patch,(bw,bh),interpolation=cv2.INTER_CUBIC)
 # Overlap-fade each vertical repeat to avoid hard horizontal seams.
 overlap=min(145,bh//3); stride=bh-overlap
 wy=np.ones(bh,np.float32)
 ramp=np.sin(np.linspace(0,np.pi/2,overlap,dtype=np.float32))**2
 wy[:overlap]=ramp;wy[-overlap:]=ramp[::-1]
 tiled=np.zeros((SZ+2*bh,bw,3),np.float32);tw=np.zeros((SZ+2*bh,bw),np.float32)
 for y0 in range(-stride,SZ+2*bh,stride):
  y1=max(0,y0);y2=min(SZ+2*bh,y0+bh)
  if y2>y1:
   wgt=wy[y1-y0:y2-y0,None]
   tiled[y1:y2]+=tile[y1-y0:y2-y0].astype('float32')*wgt[:,:,None]
   tw[y1:y2]+=wgt
 tile=np.clip(tiled/np.maximum(tw[:,:,None],1e-5),0,255).astype('uint8')
 ox=j*44+int(hrng.integers(-12,13)); oy=int(hrng.integers(bh//2,bh))
 row=np.arange(SZ,dtype=np.float32)[:,None]
 col=np.arange(bw,dtype=np.float32)[None,:]
 mapx=np.broadcast_to(col+7*np.sin(row*.012+j*.69)+3*np.sin(row*.027+j), (SZ,bw)).astype('float32')
 mapy=np.broadcast_to(row+oy,(SZ,bw)).astype('float32')
 warped=cv2.remap(tile,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
 edge=np.sin(np.pi*(np.arange(bw,dtype=np.float32)+.5)/bw)**1.3
 edge=np.broadcast_to(edge,(SZ,bw))
 x0=max(0,ox);x1=min(SZ,ox+bw)
 if x1>x0:
  ww=edge[:,x0-ox:x1-ox]
  hair[:,x0:x1]+=warped[:,x0-ox:x1-ox].astype('float32')*ww[:,:,None]
  weight[:,x0:x1]+=ww
hair/=np.maximum(weight[:,:,None],1e-3)
# Add fine strands, following broad flowing paths rather than disconnected dots.
strand=np.zeros_like(im); strand_a=np.zeros((SZ,SZ),np.uint8)
for j in range(780):
 x0=float(hrng.uniform(-20,740)); phase=float(hrng.uniform(0,6.283)); amp=float(hrng.uniform(1,13))
 pts=np.array([(int(x0+amp*np.sin(y/125.0+phase)+3*np.sin(y/53.0+phase*.7)),y) for y in range(0,SZ+24,24)],np.int32)
 if hrng.random()<.72: col=(27,44,65)
 else: col=(78,125,178)
 alpha=int(hrng.integers(7,28))
 cv2.polylines(strand,[pts],False,col,1,cv2.LINE_AA)
 cv2.polylines(strand_a,[pts],False,alpha,1,cv2.LINE_AA)
sa=strand_a.astype('float32')[:,:,None]/255.0
hair=hair*(1-sa)+strand.astype('float32')*sa
# Back dress: repeat a patch of the already-photographed cloth, with warps.
dx=triangle(xx*.52 + 8*np.sin(yy*.009),88)
dy=triangle(yy*.69 + 4*np.sin(xx*.029),137)
dress=sample_crop(im,312,575,90,140,dx,dy).astype(np.float32)
# Blend wide, tapered hair over the guessed back of the garment.
# Fractions are relative to the silhouette cross-section.
cx=355+18*np.sin(yy/110)
hw=np.interp(yy,[0,320,400,480,560,620,675,719],[450,450,235,210,175,145,105,60])
edge=(hw-np.abs(xx-cx))/13.0
hair_alpha=np.clip(edge,0,1)
hair_alpha*=np.clip((690-yy)/70,0,1)
back=hair*hair_alpha[:,:,None]+dress*(1-hair_alpha[:,:,None])
# Gentle, noncommittal darkening for the unlit reverse.
back=np.clip(back*.94,0,255).astype('uint8')
cv2.imwrite(str(PRE/'guessed_back_texture.jpg'),back)
front=np.dstack([cv2.cvtColor(im,cv2.COLOR_BGR2RGB),fg_soft])
cv2.imwrite(str(PRE/'front_rgba.png'),cv2.cvtColor(front,cv2.COLOR_RGBA2BGRA))
print('Prepared local segmentation/background/estimated textures. First subject row:',Y_START,flush=True)

if '--prep' in sys.argv: sys.exit(0)

import moderngl
ctx=moderngl.create_standalone_context(require=330,backend='egl')
print('OpenGL software renderer:',ctx.info.get('GL_RENDERER'),flush=True)
OUTSIZE=720
if '--small' in sys.argv: OUTSIZE=512

def tex(rgb_or_rgba):
 a=np.ascontiguousarray(rgb_or_rgba)
 t=ctx.texture((a.shape[1],a.shape[0]),a.shape[2],a.tobytes(),alignment=1)
 t.filter=(moderngl.LINEAR,moderngl.LINEAR)
 t.repeat_x=False;t.repeat_y=False
 return t

back_tex=tex(cv2.cvtColor(back,cv2.COLOR_BGR2RGB))
front_tex=tex(front)
bg_tex=tex(cv2.cvtColor(background,cv2.COLOR_BGR2RGB))

bgprog=ctx.program(vertex_shader='''#version 330
in vec2 in_pos;out vec2 uv;
void main(){ uv=vec2((in_pos.x+1.0)*0.5,(1.0-in_pos.y)*0.5); gl_Position=vec4(in_pos,0.999,1);}
''',fragment_shader='''#version 330
uniform sampler2D background;in vec2 uv;out vec4 frag;
void main(){frag=vec4(texture(background,uv).rgb,1.0);}
''')
buf=ctx.buffer(np.array([[-1,-1],[1,-1],[-1,1],[1,1]],dtype='f4').tobytes())
bgvao=ctx.vertex_array(bgprog,[(buf,'2f','in_pos')])

bodyprog=ctx.program(vertex_shader='''#version 330
in vec3 pos;in vec2 ufront;in vec2 uback;in float facing;
uniform float yaw;uniform float secs;
out vec2 vf;out vec2 vb;out float cf;out float vl;
void main(){
 vec3 p=pos;
 float yy=360.0-p.y;
 // Small connected neck-driven tilt, not a whole-frame zoom.
 float hw=1.0-smoothstep(270.0,410.0,yy);
 float a=.010*sin(secs*.95)*hw;
 vec2 off=vec2(p.x-24.0,p.y-30.0);
 p.x += -a*off.y;
 p.y +=  a*off.x;
 float breath=sin(secs*1.35)*smoothstep(380.0,540.0,yy)*.004;
 p.x*=1.0+breath;
 p.y+=2.0*breath*100.0;
 // Small shoulder response to the same elbow-lift gesture.
 float lift=smoothstep(1.25,2.8,secs);
 float shoulder=exp(-pow((yy-465.)/95.,2.))*smoothstep(80.,210.,pos.x);
 p.y+=3.0*shoulder*lift;
 p.x-=2.0*shoulder*lift;
 // Very slight movement of hair outside the face region.
 float side=smoothstep(80.0,150.0,abs(pos.x-25.0));
 float hm=side*smoothstep(240.,350.,yy)*(1.0-smoothstep(650.,715.,yy));
 p.x+=2.0*hm*sin(secs*.95+yy*.015);
 float c=cos(yaw),s=sin(yaw);
 float x=c*p.x+s*p.z; float z=-s*p.x+c*p.z;
 gl_Position=vec4(x/360.0,p.y/360.0,-z/1000.0,1.0);
 vf=ufront;vb=uback;cf=facing;
 vl=0.98+0.02*max(0.0,c*facing);
}
''',fragment_shader='''#version 330
uniform sampler2D ftex;uniform sampler2D btex;uniform float secs;
in vec2 vf;in vec2 vb;in float cf;in float vl;out vec4 frag;
vec2 blink_eye(vec2 u,vec2 center,float slant,float rx,float r,float R,float blink){
 vec2 p=u*720.;float dx=p.x-center.x;
 float xw=1.-smoothstep(rx*.68,rx,abs(dx));
 float line=center.y+slant*dx;float dy=p.y-line;float ad=abs(dy);
 float scale=mix(1.,.15,blink*xw);float lim=scale*r;float src=ad;
 if(ad<lim)src=ad/scale;
 else if(ad<R)src=r+(ad-lim)*(R-r)/max(R-lim,.01);
 p.y=line+sign(dy)*src;
 return p/720.;
}
void main(){
 float blink1=1.-smoothstep(.03,.16,abs(secs-1.65));
 float blink2=1.-smoothstep(.03,.16,abs(secs-11.35));
 float blink=max(blink1,blink2);
 vec2 e=blink_eye(vf,vec2(358.,160.),.22,35.,11.,18.,blink);
 e=blink_eye(e,vec2(439.,181.),.11,35.,11.,18.,blink);
 vec4 f=texture(ftex,e);vec3 b=texture(btex,vb).rgb;
 float blend=smoothstep(-.25,.20,cf);
 vec3 col=mix(b,f.rgb,blend);
 float alpha=mix(1.0,f.a,smoothstep(-.08,.24,cf));
 if(alpha<.03)discard;
 frag=vec4(col*vl,alpha);
}
''')
# Grid surface with curved depth and explicit, very approximate nose profile.
rows=np.linspace(max(Y_START,0),719,354,dtype=np.float32)
theta=np.linspace(0,2*np.pi,225,dtype=np.float32)
row=np.broadcast_to(rows[:,None],(len(rows),len(theta)))
th=np.broadcast_to(theta[None,:],row.shape)
l=np.interp(rows,np.arange(SZ),L)[:,None]; r=np.interp(rows,np.arange(SZ),R)[:,None]
x=(l+r)*.5+(r-l)*.5*np.sin(th)
rz=np.interp(rows,[0,16,30,70,180,285,370,430,520,719],[2,8,45,95,115,103,100,110,132,153])[:,None]
z=rz*np.cos(th)
# Nose, chin and chest get modest depth; single-view estimation remains uncertain.
front_half=np.maximum(np.cos(th),0)**3
nose=25*np.exp(-((x-390)/23)**2-((row-213)/45)**2)
chin=7*np.exp(-((x-379)/46)**2-((row-299)/24)**2)
chest=17*np.exp(-((x-360)/170)**2-((row-540)/115)**2)
z+=(nose+chin+chest)*front_half
vx=x-360;vy=360-row
fuv=np.stack([x/720,row/720],-1)
buv=np.stack([(1-np.sin(th))*.5,row/720],-1)
verts=np.concatenate([vx[...,None],vy[...,None],z[...,None],fuv,buv,np.cos(th)[...,None]],axis=2).astype('f4').reshape(-1,8)
ny,nx=row.shape
inds=[]
for k in range(ny-1):
 a=np.arange(k*nx,k*nx+nx-1,dtype='u4')
 inds.append(np.column_stack([a,a+nx,a+1,a+1,a+nx,a+nx+1]).ravel())
inds=np.concatenate(inds).astype('u4')
bv=ctx.buffer(verts.tobytes());bi=ctx.buffer(inds.tobytes())
bodyvao=ctx.vertex_array(bodyprog,[(bv,'3f 2f 2f 1f','pos','ufront','uback','facing')],bi)

# Skin and sleeve materials are sampled from the input image, not a model.
skin_patch=im[388:455,290:423]
skin_patch=cv2.resize(skin_patch,(256,256),interpolation=cv2.INTER_CUBIC)
skintex=tex(cv2.cvtColor(skin_patch,cv2.COLOR_BGR2RGB))
sleeve_patch=im[485:715,594:653]
sleeve_patch=cv2.resize(sleeve_patch,(256,512),interpolation=cv2.INTER_CUBIC)
sleevetex=tex(cv2.cvtColor(sleeve_patch,cv2.COLOR_BGR2RGB))
# Gold cuff detail is also a crop of the original trim.
cuffim=cv2.resize(im[450:475,470:510],(128,64),interpolation=cv2.INTER_CUBIC)
cufftex=tex(cv2.cvtColor(cuffim,cv2.COLOR_BGR2RGB))
# Muted warm-pink nails, with a delicate highlight rather than white circles.
nailim=np.empty((32,32,3),np.uint8);nailim[:]=(157,188,229)
cv2.ellipse(nailim,(10,9),(4,7),-18,0,360,(171,202,239),-1,cv2.LINE_AA)
nailtex=tex(cv2.cvtColor(nailim,cv2.COLOR_BGR2RGB))

objprog=ctx.program(vertex_shader='''#version 330
in vec3 pos;in vec3 normal;in vec2 uv;
uniform mat4 model;uniform float yaw;uniform float secs;uniform int kind;
out vec3 vn;out vec2 tuv;out vec3 localpos;out vec3 localnorm;
void main(){
 vec3 part=pos;
 // Tiny, coordinated finger flex after the elbow-driven lift. The nail
 // surfaces receive the same deformation as the fingertip mesh.
 if(kind==2 || kind==3){
  float bend=smoothstep(54.,93.,part.y);
  float flex=.55+.45*sin(secs*1.6+part.x*.035);
  part.z-=3.0*bend*bend*flex;
  part.y-=1.0*bend*bend*flex;
 }
 vec3 p=(model*vec4(part,1.0)).xyz;
 vec3 n=normalize(mat3(model)*normal);
 float c=cos(yaw),s=sin(yaw);
 vec3 q=vec3(c*p.x+s*p.z,p.y,-s*p.x+c*p.z);
 vn=normalize(vec3(c*n.x+s*n.z,n.y,-s*n.x+c*n.z));
 localpos=pos;localnorm=normal;
 tuv=uv;gl_Position=vec4(q.x/360.0,q.y/360.0,-q.z/1000.0,1.0);
}
''',fragment_shader='''#version 330
uniform sampler2D mattex;uniform float alpha;uniform float is_skin;uniform int kind;
in vec3 vn;in vec2 tuv;in vec3 localpos;in vec3 localnorm;out vec4 frag;
float trace(vec2 p,vec2 a,vec2 b,float w){
 vec2 v=b-a;float s=clamp(dot(p-a,v)/max(dot(v,v),.001),0.,1.);
 vec2 d=p-(a+v*s);return exp(-dot(d,d)/(w*w));
}
void main(){
 vec3 n=normalize(vn);vec3 l=normalize(vec3(-.28,.35,.89));
 float diffuse=max(dot(n,l),0.0);
 vec3 c=texture(mattex,tuv).rgb;
 // Delicate procedural texture follows the palm and finger geometry, rather
 // than being pasted on the screen; the actual hand shape remains guessed.
 float show=smoothstep(-.1,.45,localnorm.z);
 if(kind==1){
  float ridge=0.;float knuckle=0.;
  for(int i=0;i<4;i++){
   float x=float(i)*11.2-16.8;
   float tx=mix(x*.35,x,smoothstep(8.,54.,localpos.y));
   ridge+=exp(-pow((localpos.x-tx)/1.9,2.))*smoothstep(8.,20.,localpos.y)*(1.-smoothstep(42.,52.,localpos.y));
   knuckle+=exp(-pow((localpos.x-x)/4.0,2.)-pow((localpos.y-50.)/4.,2.));
  }
  float wrist=trace(localpos.xy,vec2(-10.,5.),vec2(10.,5.),.55);
  c*=1.+show*(.028*ridge-.045*knuckle-.045*wrist);
 }
 if(kind==2){
  float marks=0.;
  marks+=trace(localpos.xy,vec2(-20.3,62.5),vec2(-13.7,63.0),.55);
  marks+=trace(localpos.xy,vec2(-20.,74.),vec2(-14.,74.5),.48);
  marks+=trace(localpos.xy,vec2(-8.6,68.0),vec2(-2.,68.5),.55);
  marks+=trace(localpos.xy,vec2(-8.4,81.0),vec2(-2.,81.5),.48);
  marks+=trace(localpos.xy,vec2(3.,66.0),vec2(9.5,66.5),.55);
  marks+=trace(localpos.xy,vec2(3.2,79.0),vec2(9.3,79.5),.48);
  marks+=trace(localpos.xy,vec2(14.,59.),vec2(20.,59.5),.55);
  marks+=trace(localpos.xy,vec2(14.,70.),vec2(20.,70.5),.48);
  c*=1.-show*.09*clamp(marks,0.,1.);
 }
 if(kind==1 || kind==2){
  vec2 q=floor(localpos.xy*3.0);float noise=fract(sin(dot(q,vec2(12.9898,78.233)))*43758.5453)-.5;
  c*=1.+.016*noise;
 }
 float sh=mix(.80+.20*diffuse,.75+.25*diffuse,is_skin);
 float hi=pow(max(dot(reflect(-l,n),vec3(0,0,1)),0.0),18.)*.05*is_skin;
 frag=vec4(c*sh+hi,alpha);
}
''')

# Each mesh vertex: position, normal, material UV.
def mesh_vertex(x,y,z,nx,ny,nz,u,v):return (x,y,z,nx,ny,nz,u,v)
def make_ringmesh(rings,n=32,cloth_uv=False):
 # rings: y, x-centre, z-centre, x-radius, z-radius
 vv=[]; ii=[]
 for j,(y,cx,cz,rx,rz2) in enumerate(rings):
  for k in range(n+1):
   th=k/n*2*np.pi
   nx0=np.cos(th);nz0=np.sin(th)
   # Project the original fabric crop across the sleeve instead of wrapping
   # a tiny part of it into stretched horizontal bands.
   uu=(1+nx0)*.5 if cloth_uv else k/n
   vvcoord=1-j/max(1,len(rings)-1) if cloth_uv else j/max(1,len(rings)-1)
   vv.append(mesh_vertex(cx+rx*nx0,y,cz+rz2*nz0,nx0,0,nz0,uu,vvcoord))
 for j in range(len(rings)-1):
  for k in range(n):
   a=j*(n+1)+k;b=a+n+1
   ii.extend([a,b,a+1,a+1,b,b+1])
 return np.asarray(vv,dtype='f4'),np.asarray(ii,dtype='u4')

def create_vao(v,i):
 vbo=ctx.buffer(np.ascontiguousarray(v,dtype='f4').tobytes());ibo=ctx.buffer(np.ascontiguousarray(i,dtype='u4').tobytes())
 return ctx.vertex_array(objprog,[(vbo,'3f 3f 2f','pos','normal','uv')],ibo)

# Sleeve tube: tapered wrist and soft fabric, with a cuff.
arm_len=215.0
sleeve_rings=[]
for t in np.linspace(0,1,18):
 r0=37.0*(1-t)+22.0*t
 r0*=1+0.018*np.sin(9*t)
 sleeve_rings.append((arm_len*t,0,0,r0,r0*.84))
sleevevao=create_vao(*make_ringmesh(sleeve_rings,36,cloth_uv=True))
cuff_rings=[(arm_len-9,0,0,23.0,19.2),(arm_len-5,0,0,24.2,20.2),(arm_len,0,0,23.2,19.4),(arm_len+2,0,0,21.7,18.2)]
cuffvao=create_vao(*make_ringmesh(cuff_rings,36))

# Palm and wrist made as a single contiguous set of rounded cross-sections.
palm_rings=[(0,0,0,16,11),(6,0,0,17,11),(14,0,0,19,11.5),(25,1,0,22,10.7),(37,1,0,23,9.5),(47,1,0,22,8.2),(54,0,0,19,7.2),(57,0,0,16,5)]
palmvao=create_vao(*make_ringmesh(palm_rings,48))

def finger_mesh(x0,y0,length,width,phase=0.0):
 # continuous phalanges, gently curved rather than disconnected cylinders
 rings=[]
 for k in range(14):
  t=k/13
  if t<.10:r=.82+.18*t/.10
  elif t<.7:r=1-.10*t
  else:r=max(.08,math.sqrt(max(0,1-((t-.70)/.31)**2))*.94)
  cx=x0+(x0/17.0)*2.3*t+1.1*np.sin(t*2+phase)*t
  cy=y0+length*t
  cz=-1.4*t*t
  rings.append((cy,cx,cz,width*r,width*.78*r))
 return make_ringmesh(rings,20)
finger_infos=[(-17,51,34.0,4.65),(-5.3,54,43.0,5.0),(6.2,53,40.0,4.8),(17,49,31.0,4.3)]
fingervao=[create_vao(*finger_mesh(x,y,l,w,i)) for i,(x,y,l,w) in enumerate(finger_infos)]
# Thumb: oblique two-joint silhouette blending into the palm.
def rotated_mesh(v,ang,tx,ty,tz):
 v=v.copy();c=math.cos(ang);s=math.sin(ang)
 x=v[:,0].copy();y=v[:,1].copy();nx=v[:,3].copy();ny=v[:,4].copy()
 v[:,0]=c*x-s*y+tx;v[:,1]=s*x+c*y+ty;v[:,2]+=tz
 v[:,3]=c*nx-s*ny;v[:,4]=s*nx+c*ny
 return v
thumb_v,thumb_i=finger_mesh(0,0,39,6.1,1.2)
thumb_v=rotated_mesh(thumb_v,math.radians(31),-17,12,1.0)
thumbvao=create_vao(thumb_v,thumb_i)

# Rounded, shallow fingernails on the forward-facing side of each finger.
def ellipsoid(cx,cy,cz,rx,ry,rz,nlat=10,nlon=20):
 vv=[];idx=[]
 for i in range(nlat+1):
  ph=-math.pi/2+math.pi*i/nlat
  for j in range(nlon+1):
   th=2*math.pi*j/nlon
   a=math.cos(ph)*math.cos(th);b=math.sin(ph);c=math.cos(ph)*math.sin(th)
   norm=np.array([a/max(rx,.01),b/max(ry,.01),c/max(rz,.01)]);norm=norm/(np.linalg.norm(norm)+1e-8)
   vv.append(mesh_vertex(cx+rx*a,cy+ry*b,cz+rz*c,*norm,j/nlon,i/nlat))
 for i in range(nlat):
  for j in range(nlon):
   q=i*(nlon+1)+j;r=q+nlon+1;idx.extend([q,r,q+1,q+1,r,r+1])
 return np.asarray(vv,dtype='f4'),np.asarray(idx,dtype='u4')
# One packed set of nails (each stays on its finger because finger flex is restrained).
nv=[];ni=[];offset=0
for index,(x0,y0,l,w) in enumerate(finger_infos):
 xpos=x0+(x0/17.0)*2.3*.85+1.1*math.sin(1.7+index)*.85
 v,i=ellipsoid(xpos,y0+l-6,3.55,w*.54,3.25,.65)
 nv.append(v);ni.append(i+offset);offset+=len(v)
v,i=ellipsoid(-34.5,42.0,5.0,2.6,3.0,.65)
nv.append(v);ni.append(i+offset)
nailsvao=create_vao(np.concatenate(nv),np.concatenate(ni))

# Transient points are born around hair/embroidery, move with the rotating
# surface, fade out and are re-born at a different photographed source point.
# They are deliberately subtle; they do not replace the articulated motion.
rng=np.random.default_rng(155)
hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
gold=(yy>440)&(hsv[:,:,0]>8)&(hsv[:,:,0]<42)&(hsv[:,:,1]>55)&(hsv[:,:,2]>135)
hairmask=(yy>190)&(yy<660)&((xx<285)|(xx>500))&(hsv[:,:,1]>65)&(hsv[:,:,2]>65)
candidate_y,candidate_x=np.where((gold|hairmask)&(fg>0))
particles=[]
for j in range(105):
 life=float(rng.uniform(.65,1.65))
 particles.append((int(rng.integers(0,len(candidate_x))),float(rng.uniform(0,life)),life,float(rng.uniform(-32,32)),float(rng.uniform(-78,-22)),float(rng.uniform(.5,1.25)),1 if j%3 else -1))

color=ctx.texture((OUTSIZE,OUTSIZE),4)
depth=ctx.depth_renderbuffer((OUTSIZE,OUTSIZE))
fbo=ctx.framebuffer(color_attachments=[color],depth_attachment=depth)
fbo.use();ctx.viewport=(0,0,OUTSIZE,OUTSIZE)
ctx.enable(moderngl.BLEND)
ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA)

def ease(a):
 a=max(0.,min(1.,a));return a*a*(3-2*a)
def rotation(t):
 # Hold still for the gesture, then show both sides and the guessed back.
 return 2*np.pi*ease((t-3.2)/7.8)
def pose(t):
 # One smooth elbow bend; maintain fixed forearm length.
 progress=ease((t-.35)/2.65)
 a=np.pi*progress
 # The elbow stays at the edge of the original sleeve; the forearm arcs
 # forward and gently inward, keeping its length fixed throughout the lift.
 upper=np.array([-.23*progress,-math.cos(a),math.sin(a)*.97])
 upper/=np.linalg.norm(upper)
 bx=np.array([1.,0.,0.])-upper*upper[0];bx/=np.linalg.norm(bx)
 bz=np.cross(bx,upper)
 origin=np.array([296.,-350.,102.])
 arm=np.eye(4,dtype='f4');arm[:3,0]=bx;arm[:3,1]=upper;arm[:3,2]=bz;arm[:3,3]=origin
 # The palm is sized relative to the head and stays joined to the cuff.
 # A small wrist follow-through avoids a mechanical, perfectly locked pose.
 wrist_a=.035*math.sin(t*2.0)*ease((t-1.5)/1.5)
 c=math.cos(wrist_a);s=math.sin(wrist_a)
 local=np.eye(4,dtype='f4');local[:2,:2]=np.array([[c,-s],[s,c]]);local[1,3]=arm_len
 scale=np.diag([1.35,1.42,1.30,1.]).astype('f4')
 hand=arm@local@scale
 return arm,hand,ease((t-.1)/.45)

def setmat(mat):objprog['model'].write(np.ascontiguousarray(mat.T,dtype='f4').tobytes())
def drawmesh(vao,texture,mat,alpha=1,skin=0,kind=0):
 setmat(mat);objprog['alpha'].value=float(alpha);objprog['is_skin'].value=float(skin);objprog['kind'].value=int(kind)
 texture.use(2);objprog['mattex'].value=2;vao.render()

def render(t):
 fbo.clear(0,0,0,1,depth=1)
 ctx.disable(moderngl.DEPTH_TEST)
 bg_tex.use(0);bgprog['background'].value=0;bgvao.render(mode=moderngl.TRIANGLE_STRIP)
 ctx.enable(moderngl.DEPTH_TEST)
 yaw=rotation(t)
 front_tex.use(0);back_tex.use(1);bodyprog['ftex'].value=0;bodyprog['btex'].value=1
 bodyprog['yaw'].value=float(yaw);bodyprog['secs'].value=float(t)
 bodyvao.render()
 objprog['yaw'].value=float(yaw);objprog['secs'].value=float(t)
 arm,hand,alpha=pose(t)
 if alpha>.01:
  drawmesh(sleevevao,sleevetex,arm,alpha,0,0)
  drawmesh(cuffvao,cufftex,arm,alpha,0,0)
  drawmesh(palmvao,skintex,hand,alpha,1,1)
  for vao in fingervao:drawmesh(vao,skintex,hand,alpha,1,2)
  drawmesh(thumbvao,skintex,hand,alpha,1,2)
  drawmesh(nailsvao,nailtex,hand,alpha,.75,3)
 data=fbo.read(components=3,alignment=1)
 rgb=np.frombuffer(data,dtype=np.uint8).reshape(OUTSIZE,OUTSIZE,3)[::-1].copy()
 out=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
 # Small transient particles track the approximate front/back surface.
 overlay=np.zeros_like(out); scale=OUTSIZE/720
 co,si=math.cos(yaw),math.sin(yaw)
 for index,phase,life,vx,vy,sz,side in particles:
  age=(t+phase)%life;cycle=int((t+phase)//life)
  # Every generation is assigned a fresh source point.
  ii=(index+cycle*7919)%len(candidate_x)
  x=float(candidate_x[ii]);y=float(candidate_y[ii]);yi=min(719,int(y))
  mid=(float(L[yi])+float(R[yi]))*.5;radius=max((float(R[yi])-float(L[yi]))*.5,1.)
  nx=max(-.999,min(.999,(x-mid)/radius));nz=side*math.sqrt(max(0.,1-nx*nx))
  facing=max(0.,min(1.,(-si*nx+co*nz)*3.0))
  op=math.sin(math.pi*age/life)**2*facing
  if op>.08:
   rz0=float(np.interp(y,[0,16,30,70,180,285,370,430,520,719],[2,8,45,95,115,103,100,110,132,153]))
   px=360+(x-360)*co+rz0*nz*si+vx*age
   py=y+vy*age
   # Motion stretches a point into a very short luminous trace.
   col=tuple(int(v*op) for v in (65,105,150))
   end=(int(px*scale),int(py*scale));start=(int((px-vx*.025)*scale),int((py-vy*.025)*scale))
   cv2.line(overlay,start,end,col,max(1,int(sz*scale)),cv2.LINE_AA)
 out=cv2.addWeighted(out,1.,overlay,.25,0) if t>0 else out
 return out

if '--samples' in sys.argv:
 ts=[0,1.65,2.0,3.15,4.2,5.15,6.0,7.1,8.1,9.0,10.0,11.1]
 if '--raise-samples' in sys.argv: ts=[0,.6,1.0,1.4,1.6,1.8,2.0,2.2,2.4,2.6,2.8,3.0]
 for k,t in enumerate(ts):
  o=render(t);cv2.imwrite(str(PRE/f'sample_{k:02d}_{t:.2f}.jpg'),o,[cv2.IMWRITE_JPEG_QUALITY,92]);print('sample',k,t,flush=True)
 # Labelled contact sheet is only an internal diagnostic.
 samplew=240;sampleh=240
 sheet=np.zeros((4*(sampleh+28),3*samplew,3),dtype='uint8')
 for k,t in enumerate(ts):
  p=str(PRE/f'sample_{k:02d}_{t:.2f}.jpg');imk=cv2.imread(p);imk=cv2.resize(imk,(samplew,sampleh))
  y=(k//3)*(sampleh+28);x=(k%3)*samplew;sheet[y:y+sampleh,x:x+samplew]=imk
  cv2.putText(sheet,f'{t:.2f} sec',(x+8,y+sampleh+20),cv2.FONT_HERSHEY_SIMPLEX,.5,(240,240,240),1,cv2.LINE_AA)
 cv2.imwrite(str(PRE/'contact.jpg'),sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
 sys.exit(0)

fps=24;dur=11.7;count=round(fps*dur)
outpath=str(ROOT/'محاولة_تحريك_ثلاثية_الأبعاد.mp4')
import imageio_ffmpeg
ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
cmd=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{OUTSIZE}x{OUTSIZE}','-r',str(fps),'-i','-',
 '-an','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',outpath]
process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
start=time.time()
for i in range(count):
 o=render(i/fps);process.stdin.write(o.tobytes())
 if i%24==0:print(f'frame {i}/{count}; {time.time()-start:.1f}s',flush=True)
process.stdin.close();error=process.stderr.read().decode();rc=process.wait()
if rc:raise RuntimeError('ffmpeg: '+error)
print('DONE',outpath,os.path.getsize(outpath),'bytes in',time.time()-start,'seconds',flush=True)
