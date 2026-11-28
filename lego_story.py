#!/usr/bin/env python3
"""قطرة أمل: locally constructed LEGO-style scene and 18-second animation.
All characters, surfaces, particles and music are built procedurally here.
No external generative model, source image or 3D asset is used.
"""
import os,sys,math,time,wave,subprocess
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
import moderngl
import imageio_ffmpeg

ROOT=Path('/home/user')
PRE=ROOT/'preview_frames'/'lego_work'
PRE.mkdir(parents=True,exist_ok=True)
IMAGE_PATH=ROOT/'مشهد_ليغو_قطرة_أمل.png'
VIDEO_PATH=ROOT/'قصة_ليغو_قطرة_أمل.mp4'
W,H=1280,720
FPS=24
DURATION=18
if '--small' in sys.argv:W,H=960,540
rng=np.random.default_rng(127)

# ---- Matrix helpers --------------------------------------------------------
def T(x=0.,y=0.,z=0.):
 m=np.eye(4,dtype='f4');m[:3,3]=(x,y,z);return m
def S(x=1.,y=1.,z=1.):
 return np.diag(np.array([x,y,z,1],dtype='f4'))
def Rx(a):
 c,s=math.cos(a),math.sin(a);m=np.eye(4,dtype='f4');m[1,1]=c;m[1,2]=-s;m[2,1]=s;m[2,2]=c;return m
def Ry(a):
 c,s=math.cos(a),math.sin(a);m=np.eye(4,dtype='f4');m[0,0]=c;m[0,2]=s;m[2,0]=-s;m[2,2]=c;return m
def Rz(a):
 c,s=math.cos(a),math.sin(a);m=np.eye(4,dtype='f4');m[0,0]=c;m[0,1]=-s;m[1,0]=s;m[1,1]=c;return m
def normalize(v):
 v=np.array(v,dtype='f4');return v/(np.linalg.norm(v)+1e-9)
def lookat(eye,target,up=(0,1,0)):
 e=np.array(eye,dtype='f4');f=normalize(np.array(target,dtype='f4')-e);s=normalize(np.cross(f,up));u=np.cross(s,f)
 m=np.eye(4,dtype='f4');m[0,:3]=s;m[1,:3]=u;m[2,:3]=-f;m[:3,3]=-m[:3,:3]@e;return m
def perspective(fov,aspect,near,far):
 q=1/math.tan(math.radians(fov)/2);m=np.zeros((4,4),dtype='f4');m[0,0]=q/aspect;m[1,1]=q;m[2,2]=(far+near)/(near-far);m[2,3]=2*far*near/(near-far);m[3,2]=-1;return m
def ortho(l,r,b,t,n,f):
 m=np.eye(4,dtype='f4');m[0,0]=2/(r-l);m[1,1]=2/(t-b);m[2,2]=-2/(f-n);m[0,3]=-(r+l)/(r-l);m[1,3]=-(t+b)/(t-b);m[2,3]=-(f+n)/(f-n);return m
def matwrite(uniform,m):uniform.write(np.ascontiguousarray(np.asarray(m,dtype='f4').T).tobytes())
def ease(x):
 x=max(0.,min(1.,float(x)));return x*x*(3-2*x)
def window(t,a,b,c,d):return ease((t-a)/(b-a))*(1-ease((t-c)/(d-c)))
def clamp(x,a,b):return max(a,min(b,x))

def between(a,b,diam):
 a=np.asarray(a,dtype='f4');b=np.asarray(b,dtype='f4');v=b-a;length=float(np.linalg.norm(v));u=v/max(length,1e-6)
 ref=np.array([0.,0.,1.],dtype='f4') if abs(u[2])<.94 else np.array([1.,0.,0.],dtype='f4')
 bx=normalize(np.cross(u,ref));bz=normalize(np.cross(bx,u));m=np.eye(4,dtype='f4');m[:3,0]=bx*diam;m[:3,1]=u*length;m[:3,2]=bz*diam;m[:3,3]=(a+b)*.5;return m

# ---- Procedural geometry ---------------------------------------------------
def box_mesh():
 # Rounded box made from six subdivided faces. The rounded bevel catches light.
 r=.085
 grid=np.array([-.5,-.49,-.47,-.445,-.415,.415,.445,.47,.49,.5])
 vertices=[];indices=[]
 for axis in range(3):
  for side in [-1,1]:
   others=[q for q in range(3) if q!=axis];base=len(vertices)
   for u in grid:
    for v in grid:
     p=np.zeros(3);p[axis]=side*.5;p[others[0]]=u;p[others[1]]=v
     inner=np.clip(p,-.5+r,.5-r);d=p-inner;n=d/(np.linalg.norm(d)+1e-10);pos=inner+r*n
     vertices.append((*pos,*n))
   N=len(grid)
   for i in range(N-1):
    for j in range(N-1):
     a=base+i*N+j;b=a+N;indices.extend((a,b,a+1,a+1,b,b+1))
 return np.array(vertices,dtype='f4'),np.array(indices,dtype='u4')

def cylinder_mesh(n=36):
 vertices=[];ind=[]
 for i in range(2):
  y=-.5+i
  for j in range(n+1):
   a=2*math.pi*j/n;x=math.cos(a);z=math.sin(a)
   vertices.append((.5*x,y,.5*z,x,0,z))
 for j in range(n):
  a=j;b=j+n+1;ind.extend((a,b,a+1,a+1,b,b+1))
 for side in [-1,1]:
  center=len(vertices);vertices.append((0,side*.5,0,0,side,0))
  for j in range(n+1):
   a=2*math.pi*j/n;vertices.append((.5*math.cos(a),side*.5,.5*math.sin(a),0,side,0))
  for j in range(n):ind.extend((center,center+1+j,center+2+j))
 return np.array(vertices,dtype='f4'),np.array(ind,dtype='u4')

def sphere_mesh(nlat=16,nlon=24):
 vertices=[];ind=[]
 for i in range(nlat+1):
  p=math.pi*i/nlat
  for j in range(nlon+1):
   th=2*math.pi*j/nlon;x=math.sin(p)*math.cos(th);y=math.cos(p);z=math.sin(p)*math.sin(th)
   vertices.append((.5*x,.5*y,.5*z,x,y,z))
 for i in range(nlat):
  for j in range(nlon):
   a=i*(nlon+1)+j;b=a+nlon+1;ind.extend((a,b,a+1,a+1,b,b+1))
 return np.array(vertices,dtype='f4'),np.array(ind,dtype='u4')

def lathe_mesh(profile,n=48):
 # profile pairs (height, radius), smoothed with local finite differences
 v=[];idx=[]
 for i,(y,r) in enumerate(profile):
  lo=max(i-1,0);hi=min(i+1,len(profile)-1)
  dy=profile[hi][0]-profile[lo][0];dr=profile[hi][1]-profile[lo][1]
  nr=dy;ny=-dr;nl=math.sqrt(nr*nr+ny*ny) or 1
  for j in range(n+1):
   a=2*math.pi*j/n;x,z=math.cos(a),math.sin(a)
   v.append((r*x,y,r*z,nr*x/nl,ny/nl,nr*z/nl))
 for i in range(len(profile)-1):
  for j in range(n):
   a=i*(n+1)+j;b=a+n+1;idx.extend((a,b,a+1,a+1,b,b+1))
 return np.array(v,dtype='f4'),np.array(idx,dtype='u4')

def claw_mesh():
 # A molded C grip, with a gap at +X. It is connected to its wrist.
 v=[];idx=[];n=28;m=10;R=.16;rr=.065
 for i in range(n+1):
  a=math.radians(52+(308-52)*i/n)
  for j in range(m+1):
   b=2*math.pi*j/m
   x=(R+rr*math.cos(b))*math.cos(a);y=(R+rr*math.cos(b))*math.sin(a);z=rr*math.sin(b)
   v.append((x,y,z,math.cos(b)*math.cos(a),math.cos(b)*math.sin(a),math.sin(b)))
 for i in range(n):
  for j in range(m):
   a=i*(m+1)+j;b=a+m+1;idx.extend((a,b,a+1,a+1,b,b+1))
 return np.array(v,dtype='f4'),np.array(idx,dtype='u4')

basev,basei=box_mesh();torv=basev.copy()
# Smaller shoulders / wider waist, as in a toy figure.
for row in torv:
 factor=1.17-.20*(row[1]+.5);row[0]*=factor

headprof=[(-.47,.37),(-.45,.44),(-.40,.475),(-.34,.49),(.32,.49),(.40,.47),(.45,.43),(.47,.37)]
hairprof=[(-.03,.50),(.04,.52),(.12,.50),(.21,.45),(.29,.36),(.35,.19),(.37,.02)]
potprof=[(0,.32),(.05,.36),(.62,.43),(.70,.46),(.75,.46),(.78,.40)]
meshes_data={'box':(basev,basei),'torso':(torv,basei),'cyl':cylinder_mesh(),'sphere':sphere_mesh(),
             'head':lathe_mesh(headprof),'hair':lathe_mesh(hairprof),'pot':lathe_mesh(potprof),
             'claw':claw_mesh()}

# ---- GPU-compatible, locally rendered scene --------------------------------
ctx=moderngl.create_standalone_context(require=330,backend='egl')
print('Local renderer:',ctx.info.get('GL_RENDERER'),flush=True)
mainprog=ctx.program(vertex_shader='''#version 330
in vec3 position;in vec3 normal;
in vec4 m0;in vec4 m1;in vec4 m2;in vec4 m3;in vec4 material;
uniform mat4 vp;uniform mat4 lightvp;
out vec3 wpos;out vec3 nrm;out vec4 col;out vec4 shpos;
void main(){
 mat4 model=mat4(m0,m1,m2,m3);vec4 w=model*vec4(position,1.0);
 wpos=w.xyz;nrm=normalize(transpose(inverse(mat3(model)))*normal);col=material;
 shpos=lightvp*w;gl_Position=vp*w;
}
''',fragment_shader='''#version 330
uniform sampler2DShadow shadowmap;uniform vec3 lightpos;uniform vec3 eyepos;
in vec3 wpos;in vec3 nrm;in vec4 col;in vec4 shpos;out vec4 frag;
float shadowing(){
 vec3 p=shpos.xyz/shpos.w*.5+.5;
 if(p.x<0.||p.x>1.||p.y<0.||p.y>1.||p.z<0.||p.z>1.)return 1.;
 float s=0.;float z=p.z-.0018;
 s+=texture(shadowmap,vec3(p.xy+vec2(-.0010,-.0010),z));
 s+=texture(shadowmap,vec3(p.xy+vec2(.0010,-.0010),z));
 s+=texture(shadowmap,vec3(p.xy+vec2(-.0010,.0010),z));
 s+=texture(shadowmap,vec3(p.xy+vec2(.0010,.0010),z));
 return s*.25;
}
void main(){
 vec3 n=normalize(nrm),l=normalize(lightpos-wpos),v=normalize(eyepos-wpos);
 float d=max(dot(n,l),0.);float sh=shadowing();
 float spec=pow(max(dot(reflect(-l,n),v),0.),45.)*col.a;
 float fill=max(dot(n,normalize(vec3(.7,.4,-.6))),0.)*.08;
 vec3 c=col.rgb*(.58+fill+.43*d*(.35+.65*sh))+vec3(.24)*spec*(.45+.55*sh);
 frag=vec4(clamp(c,0.,1.),1.);
}
''')
shadowprog=ctx.program(vertex_shader='''#version 330
in vec3 position;in vec4 m0;in vec4 m1;in vec4 m2;in vec4 m3;
uniform mat4 lightvp;
void main(){gl_Position=lightvp*mat4(m0,m1,m2,m3)*vec4(position,1.);}
''',fragment_shader='''#version 330
void main(){}
''')
backprog=ctx.program(vertex_shader='''#version 330
in vec2 position;out vec2 uv;
void main(){uv=(position+1.)*.5;gl_Position=vec4(position,0.9999,1.);}
''',fragment_shader='''#version 330
in vec2 uv;out vec4 frag;
void main(){
 vec3 low=vec3(.86,.90,.81),high=vec3(.65,.80,.87);
 vec3 c=mix(low,high,smoothstep(.04,.98,uv.y));
 float glow=exp(-pow((uv.x-.23)/.48,2.)-pow((uv.y-.78)/.65,2.));
 c+=vec3(.08,.055,.025)*glow;
 float vign=.96+.04*exp(-3.*length(uv-vec2(.5,.5)));
 frag=vec4(c*vign,1.);
}
''')
qbuf=ctx.buffer(np.array([[-1,-1],[1,-1],[-1,1],[1,1]],dtype='f4').tobytes())
backvao=ctx.vertex_array(backprog,[(qbuf,'2f','position')])

# Printed toy-face and jacket graphics, rendered as true 3D decals.
decalprog=ctx.program(vertex_shader='''#version 330
in vec3 position;in vec2 texcoord;uniform mat4 vp;uniform mat4 model;
out vec2 uv;void main(){uv=texcoord;gl_Position=vp*model*vec4(position,1.);}
''',fragment_shader='''#version 330
uniform sampler2D tex0;uniform sampler2D tex1;uniform sampler2D tex2;uniform float sad;uniform float happy;uniform float blink;
in vec2 uv;out vec4 frag;
vec2 blinkuv(vec2 uv0){
 vec2 p=uv0*512.;float eyex=max(1.-smoothstep(27.,37.,abs(p.x-166.)),1.-smoothstep(27.,37.,abs(p.x-346.)));
 float dy=p.y-207.;
 if(abs(dy)<40. && eyex>0.){
  float scale=1.-.88*blink*eyex;
  p.y=207.+clamp(dy/max(scale,.12),-42.,42.);
 }
 return p/512.;
}
void main(){vec2 p=blinkuv(uv);vec4 n=texture(tex0,p),s=texture(tex1,p),h=texture(tex2,p);
 vec4 c=mix(mix(n,s,sad),h,happy);if(c.a<.01)discard;frag=c;}
''')
dv=np.array([[-.5,-.5,0,0,1],[.5,-.5,0,1,1],[-.5,.5,0,0,0],[.5,.5,0,1,0]],dtype='f4')
dbuf=ctx.buffer(dv.tobytes());decalvao=ctx.vertex_array(decalprog,[(dbuf,'3f 2f','position','texcoord')])

def face_rgba(state):
 im=np.zeros((512,512,4),np.uint8)
 def line(a,b,color=(31,31,29,255),w=11):cv2.line(im,a,b,color,w,cv2.LINE_AA)
 # Friendly LEGO-like printed eyes with tiny white highlights.
 for x in [166,346]:
  cv2.ellipse(im,(x,207),(23,30),0,0,360,(30,31,29,255),-1,cv2.LINE_AA)
  cv2.circle(im,(x-7,198),7,(255,255,249,255),-1,cv2.LINE_AA)
 if state=='sad':
  # Inner brow corners lift: concern rather than an angry scowl.
  line((133,158),(190,146),w=9);line((322,146),(379,158),w=9)
  cv2.ellipse(im,(256,343),(67,43),0,202,338,(40,31,26,255),12,cv2.LINE_AA)
 elif state=='happy':
  line((135,156),(190,150),w=8);line((322,150),(377,156),w=8)
  cv2.ellipse(im,(256,279),(81,62),0,16,164,(34,27,24,255),13,cv2.LINE_AA)
  cv2.circle(im,(112,271),14,(224,122,86,140),-1,cv2.LINE_AA)
  cv2.circle(im,(400,271),14,(224,122,86,140),-1,cv2.LINE_AA)
 else:
  line((137,153),(190,152),w=8);line((322,152),(375,153),w=8)
  cv2.ellipse(im,(256,294),(57,29),0,15,165,(40,31,27,255),11,cv2.LINE_AA)
 return im

def shirt_rgba(which):
 a=np.zeros((512,512,4),np.uint8)
 if which=='blue':
  col=(186,232,239,220);dark=(18,74,94,210)
  cv2.line(a,(256,60),(256,467),col,9,cv2.LINE_AA)
  cv2.line(a,(125,160),(240,220),col,7,cv2.LINE_AA);cv2.line(a,(387,160),(272,220),col,7,cv2.LINE_AA)
  for y in [263,320,377]:cv2.circle(a,(268,y),5,(246,240,198,230),-1,cv2.LINE_AA)
  cv2.rectangle(a,(73,308),(196,392),dark,6,cv2.LINE_AA);cv2.rectangle(a,(315,308),(438,392),dark,6,cv2.LINE_AA)
 else:
  dark=(110,44,62,190);cream=(255,223,195,235)
  cv2.ellipse(a,(256,116),(88,57),0,5,175,cream,9,cv2.LINE_AA)
  cv2.line(a,(222,155),(213,220),cream,7,cv2.LINE_AA);cv2.line(a,(290,155),(300,220),cream,7,cv2.LINE_AA)
  # simple white flower emblem
  for ang in range(0,360,72):
   x=int(256+38*math.cos(math.radians(ang)));y=int(286+38*math.sin(math.radians(ang)))
   cv2.circle(a,(x,y),24,cream,-1,cv2.LINE_AA)
  cv2.circle(a,(256,286),21,(251,185,59,255),-1,cv2.LINE_AA)
 return a

def rgbtex(a):
 a=np.ascontiguousarray(a);t=ctx.texture((a.shape[1],a.shape[0]),a.shape[2],a.tobytes(),alignment=1)
 t.filter=(moderngl.LINEAR,moderngl.LINEAR);t.repeat_x=False;t.repeat_y=False;return t
faces=[rgbtex(face_rgba(s)) for s in ['neutral','sad','happy']]
shirts={k:rgbtex(shirt_rgba(k)) for k in ['blue','coral']}

# Instancing keeps many studs and the full local render fast on the CPU.
mesh={};MAX_INST=2048
for name,(v,i) in meshes_data.items():
 vbo=ctx.buffer(v.tobytes());ibo=ctx.buffer(i.tobytes());inst=ctx.buffer(reserve=MAX_INST*20*4,dynamic=True)
 vao=ctx.vertex_array(mainprog,[(vbo,'3f 3f','position','normal'),(inst,'4f 4f 4f 4f 4f /i','m0','m1','m2','m3','material')],ibo)
 sva=ctx.vertex_array(shadowprog,[(vbo,'3f 12x','position'),(inst,'4f 4f 4f 4f 16x /i','m0','m1','m2','m3')],ibo)
 mesh[name]=(vbo,ibo,inst,vao,sva)

shadowtex=ctx.depth_texture((1024,1024));shadowtex.compare_func='<=';shadowtex.filter=(moderngl.LINEAR,moderngl.LINEAR);shadowtex.repeat_x=False;shadowtex.repeat_y=False
shadowfbo=ctx.framebuffer(depth_attachment=shadowtex)
# Multisampling smooths hard toy edges and small studs in the final video.
msaa=min(4,ctx.max_samples)
color_ms=ctx.renderbuffer((W,H),components=4,samples=msaa)
depthbuf=ctx.depth_renderbuffer((W,H),samples=msaa)
screen=ctx.framebuffer(color_attachments=[color_ms],depth_attachment=depthbuf)
resolved_tex=ctx.texture((W,H),4);resolved=ctx.framebuffer(color_attachments=[resolved_tex])
LIGHT=(-8.,13.,10.);lightvp=ortho(-8.8,8.8,-7.5,7.5,1.,36.)@lookat(LIGHT,(0,1,0))
matwrite(shadowprog['lightvp'],lightvp);matwrite(mainprog['lightvp'],lightvp);mainprog['lightpos'].value=LIGHT

# Every entry is (mesh, transform, RGBA-as-material); alpha is shininess.
def item(out,key,m,col,shine=.32):out.append((key,m,(*col,shine)))
PALETTE={
 'base':(.18,.43,.29),'baseedge':(.12,.35,.24),'grass':(.30,.55,.31),'cream':(.84,.79,.63),
 'yellow':(1.00,.74,.10),'blue':(.07,.41,.62),'pantsA':(.10,.18,.29),'hairA':(.11,.075,.052),
 'coral':(.88,.26,.29),'pantsB':(.28,.19,.43),'hairB':(.28,.115,.055),'wood':(.40,.22,.11),
 'leaf':(.20,.50,.20),'leaf2':(.32,.62,.24),'leaf3':(.15,.41,.19),'pot':(.69,.29,.17),
 'soil':(.18,.11,.07),'water':(.30,.69,.88),'can':(.13,.57,.61),'stem':(.20,.50,.18),
 'petal':(1.00,.33,.38),'petal2':(1.00,.55,.48),'flowercenter':(1.0,.78,.12),'white':(.95,.96,.90)
}

# Stationary LEGO-style setting.
static=[]
item(static,'box',T(0,-.21,0)@S(12.2,.38,7.3),PALETTE['baseedge'],.2)
item(static,'box',T(0,-.02,0)@S(12.0,.13,7.1),PALETTE['grass'],.24)
item(static,'box',T(0,.065,.25)@S(11.5,.08,2.65),PALETTE['cream'],.20)
# Seamless path tiles: thin grout lines, but not a distracting 2-D texture.
for x in np.arange(-5.5,5.6,1.10):
 item(static,'box',T(float(x),.112,.25)@S(1.055,.035,2.58),(.87,.82,.68),.15)
# Studs on the visible grass, excluding the path and the figures' footing.
for x in np.arange(-5.7,5.8,.62):
 for z in np.arange(-3.2,3.3,.62):
  if -1.20<z<1.75:continue
  item(static,'cyl',T(float(x),.10,float(z))@S(.34,.10,.34),PALETTE['grass'],.42)
# Low fence and toy trees behind the actors.
for x in np.arange(-5.4,5.5,.65):
 item(static,'box',T(float(x),.50,-2.35)@S(.16,.94,.18),(.90,.85,.70),.16)
for yy0 in [.30,.70]:
 item(static,'box',T(0,yy0,-2.35)@S(11.0,.13,.16),(.83,.76,.60),.18)
for sx in [-4.75,4.75]:
 item(static,'box',T(sx,.90,-1.85)@S(.53,1.75,.53),PALETTE['wood'])
 for dx,dy,dz,sc,key in [(-.52,2.25,0,(1.2,.9,1.1),'leaf'),(.50,2.28,0,(1.25,.95,1.05),'leaf2'),
                        (0,2.72,0,(1.35,.95,1.2),'leaf'),(-.18,3.20,.08,(1.00,.68,.98),'leaf2')]:
  item(static,'box',T(sx+dx,dy,-1.85+dz)@S(*sc),PALETTE[key],.33)
 for dx in [-.42,.12,.48]:
  item(static,'cyl',T(sx+dx,3.58,-1.85)@S(.25,.12,.25),PALETTE['leaf2'],.4)
# Small brick clouds in the back of the miniature set.
for cloudx,cloudy,cloudz,sc in [(-1.9,5.05,-3.1,1.0),(3.5,5.28,-3.4,.72)]:
 for dx,dy,sx,sy in [(-.40,0,.9,.34),(.35,0,1.05,.34),(-.12,.23,.82,.36)]:
  item(static,'box',T(cloudx+dx*sc,cloudy+dy*sc,cloudz)@S(sx*sc,sy*sc,.38*sc),PALETTE['white'],.28)
 for dx in [-.48,0,.48]:
  item(static,'cyl',T(cloudx+dx*sc,cloudy+.21*sc,cloudz)@S(.19*sc,.09*sc,.19*sc),PALETTE['white'],.32)
# Tiny pre-existing flowers to establish the miniature garden.
for x,z,c in [(-4.2,2.45,(1.,.75,.15)),(-3.35,-1.80,(.98,.85,.84)),(3.55,2.5,(.94,.57,.64)),(4.25,-1.7,(1.,.79,.18))]:
 item(static,'cyl',T(x,.29,z)@S(.10,.38,.10),PALETTE['stem'])
 for ang in range(0,360,72):
  item(static,'sphere',T(x+.14*math.cos(math.radians(ang)),.52,z+.14*math.sin(math.radians(ang)))@S(.16,.12,.16),c,.45)
 item(static,'sphere',T(x,.54,z)@S(.16,.16,.16),PALETTE['flowercenter'],.4)

# Plant-pot is in the foreground between them.
POT_X=0.;POT_Z=.45
item(static,'pot',T(POT_X,.15,POT_Z),PALETTE['pot'],.4)
item(static,'cyl',T(POT_X,.91,POT_Z)@S(.87,.12,.87),(.76,.34,.19),.43)
item(static,'cyl',T(POT_X,.98,POT_Z)@S(.72,.035,.72),PALETTE['soil'],.08)

# ---- Character rig and story -----------------------------------------------
def actor_state(t,which):
 p=ease(t/2.8);sgn=-1 if which=='A' else 1
 x=sgn*(3.12-1.04*p)
 yaw=(-sgn)*(.78*(1-p)+.025*math.sin(t*.9))
 walk=(1-ease((t-2.25)/.55))*min(1.,t/.28)
 gait=math.sin(2*math.pi*.82*t)
 celebration=ease((t-12.2)/1.5)
 bob=.045*abs(gait)*walk + .022*celebration*(.5+.5*math.sin((t-12.3)*3.1))
 observe=window(t,2.6,3.6,9.7,11.0)
 happy=ease((t-10.0)/1.2)
 # The body responds to the task and gently shifts weight in the finale.
 lean=(-sgn)*.060*observe + .038*math.sin((t-12.3)*2.4)*celebration
 root=T(x,bob,.25)@Ry(yaw)@T(0,1.65,0)@Rz(-lean)@T(0,-1.65,0)
 pitch=.17*observe + .025*math.sin(t*1.1)*happy
 headyaw=(-sgn)*(.26*observe+.33*happy)
 sad=ease((t-2.8)/.7)*(1-ease((t-9.8)/1.0))
 return dict(root=root,x=x,yaw=yaw,walk=walk,gait=gait,bob=bob,pitch=pitch,headyaw=headyaw,sad=sad,happy=happy,sgn=sgn)

def arm_matrices(st,side,angle_z,elbow_z,forward):
 root=st['root'];up=root@T(side*.64,2.85,0)@Rz(angle_z)@Rx(forward)
 fore=up@T(0,-.73,0)@Rz(elbow_z)
 hand=fore@T(0,-.61,0)
 return up,fore,hand

def arm_parameters(t,which,st,side):
 walk=st['walk'];g=st['gait']
 forward=.42*g*walk*(-side)
 az=side*.16;elbow=side*.08
 celebration=ease((t-12.2)/1.5)
 if which=='A' and side==1:
  lift=window(t,4.3,6.0,9.4,11.3)
  az+=.82*lift;elbow+=.10*lift
 elif which=='B' and side==-1:
  point=window(t,3.8,4.8,5.55,6.5)
  az-=.68*point;elbow-=.10*point
  az-=celebration*1.65
  az+=celebration*.10*math.sin((t-13)*4.1)
 else:
  az+=side*celebration*1.82
  elbow+=side*celebration*.18*math.sin((t-12.0)*3.5)
 return az,elbow,forward

def can_mat(t,st,hand):
 tilt=-.53*window(t,5.6,6.6,9.0,10.0)
 pos=hand[:3,3]
 return T(*pos)@Ry(st['yaw'])@Rz(tilt)

def make_actor(t,which,out,decals):
 st=actor_state(t,which);root=st['root'];isA=which=='A'
 col=PALETTE['blue' if isA else 'coral'];pants=PALETTE['pantsA' if isA else 'pantsB'];hair=PALETTE['hairA' if isA else 'hairB']
 # Hip and articulated, opposing walking legs, rooted at the ground.
 item(out,'box',root@T(0,1.64,0)@S(1.18,.37,.70),pants,.38)
 for side in [-1,1]:
  dance=ease((t-13.0)/1.0)
  aa=side*(.43*st['gait']*st['walk']+.075*math.sin((t-13.)*2.4)*dance)
  leg=root@T(side*.30,1.55,0)@Rx(aa)
  item(out,'box',leg@T(0,-.71,0)@S(.54,1.42,.70),pants,.38)
  item(out,'box',leg@T(0,-1.34,.11)@S(.54,.25,.88),pants,.38)
 # Back hair is a distinct molded plastic piece behind the head/torso.
 if not isA:
  item(out,'box',root@T(0,3.43,-.36)@S(1.04,1.45,.30),hair,.56)
 # Tapered torso and a small neck peg.
 item(out,'torso',root@T(0,2.38,0)@S(1.0,1.38,.72),col,.44)
 item(out,'cyl',root@T(0,3.15,0)@S(.50,.24,.50),PALETTE['yellow'],.5)
 # Decorated front of the clothing follows the torso.
 decals.append(('shirt',root@T(0,2.38,.370)@S(1.00,1.25,1),which,0.,0.))
 # The head turns and tips around the neck, not around an arbitrary frame center.
 hd=root@T(0,3.22,0)@Ry(st['headyaw'])@Rx(st['pitch'])@T(0,.43,0)
 item(out,'head',hd,PALETTE['yellow'],.50)
 item(out,'cyl',hd@T(0,.50,0)@S(.47,.13,.47),PALETTE['yellow'],.48)
 item(out,'hair',hd@T(0,.47,0),hair,.57)
 if isA:
  item(out,'box',hd@T(-.17,.43,.39)@Rz(-.10)@S(.52,.17,.20),hair,.55)
 else:
  for side in [-1,1]:item(out,'box',hd@T(side*.45,-.02,-.03)@S(.16,.74,.33),hair,.54)
 # Face decals sit just in front of the curved yellow plastic face.
 decals.append(('face',hd@T(0,-.015,.498)@S(.92,.88,1),which,st['sad'],st['happy']))
 hands={}
 for side in [-1,1]:
  az,ez,fw=arm_parameters(t,which,st,side);up,fore,hand=arm_matrices(st,side,az,ez,fw)
  item(out,'sphere',up@S(.44,.44,.44),col,.52)
  item(out,'box',up@T(0,-.35,0)@S(.36,.72,.42),col,.48)
  item(out,'sphere',fore@S(.35,.35,.35),col,.48)
  item(out,'box',fore@T(0,-.29,0)@S(.33,.60,.38),col,.50)
  item(out,'cyl',hand@T(0,.04,0)@S(.23,.21,.23),PALETTE['yellow'],.50)
  claw=hand@Rz(-math.pi/2 if side==1 else math.pi/2)
  item(out,'claw',claw,PALETTE['yellow'],.55)
  hands[side]=hand
 if isA:
  can=can_mat(t,st,hands[1]);can_objects(can,out)
 return st,hands

def can_objects(can,out):
 teal=PALETTE['can']
 item(out,'cyl',can@T(0,-.44,0)@S(.62,.54,.62),teal,.52)
 item(out,'cyl',can@T(0,-.155,0)@S(.66,.07,.66),(.20,.68,.69),.55)
 item(out,'cyl',can@T(0,-.115,0)@S(.43,.025,.43),(.10,.37,.39),.23)
 item(out,'cyl',can@T(0,-.72,0)@S(.61,.07,.61),(.11,.48,.50),.48)
 # Spout and rounded lip; the tip location is used as the particle emitter.
 a=np.array([.25,-.37,0]);b=np.array([.66,-.05,0])
 item(out,'cyl',can@between(a,b,.17),teal,.50)
 item(out,'sphere',can@T(*b)@S(.22,.19,.22),(.24,.69,.70),.5)
 # Open arched handle, attached where the C-hand grips.
 pts=[(-.27,-.29,0),(-.26,-.08,0),(-.17,.02,0),(0,.05,0),(.16,.02,0),(.25,-.12,0)]
 for a,b in zip(pts[:-1],pts[1:]):item(out,'cyl',can@between(a,b,.075),(.16,.63,.64),.45)


def bezier(p0,p1,p2,p3,t):
 return (1-t)**3*p0+3*(1-t)**2*t*p1+3*(1-t)*t*t*p2+t**3*p3

def make_flower(t,out):
 grow=ease((t-9.25)/3.3)
 p0=np.array([POT_X,1.00,POT_Z],dtype='f4')
 p1=np.array([-.05,1.40,POT_Z],dtype='f4')
 p2=(1-grow)*np.array([.38,1.63,POT_Z],dtype='f4')+grow*np.array([-.03,1.80,POT_Z],dtype='f4')
 p3=(1-grow)*np.array([.53,1.40,POT_Z],dtype='f4')+grow*np.array([0.,2.22,POT_Z],dtype='f4')
 # A subtle elastic follow-through, not endless oscillation.
 if t>12.5:p3[0]+=.045*math.sin((t-12.5)*3.2)*math.exp(-(t-12.5)*.45)
 pts=[bezier(p0,p1,p2,p3,i/10) for i in range(11)]
 for a,b in zip(pts[:-1],pts[1:]):item(out,'cyl',between(a,b,.11),PALETTE['stem'],.4)
 # molded green leaf plates rotate from the stem.
 for k,sgn in [(3,-1),(5,1)]:
  mid=pts[k]
  item(out,'sphere',T(mid[0]+sgn*.22,mid[1]+.10,mid[2])@Rz(-sgn*.7)@S(.25,.58,.12),PALETTE['leaf2'],.44)
 # The bloom is visible even before recovery but is smaller and drooping.
 bloom=.65+.35*grow;flower=T(*p3)@Rz(-.65*(1-grow))
 for j in range(6):
  a=2*math.pi*j/6
  # Petals are rounded plastic plates, facing the viewer (+Z).
  pm=flower@Rz(a)@T(0,.24*bloom,0)@S(.30*bloom,.48*bloom,.15)
  item(out,'sphere',pm,PALETTE['petal' if j%2 else 'petal2'],.50)
 item(out,'sphere',flower@T(0,0,.10)@S(.31,.31,.16),PALETTE['flowercenter'],.48)


def get_can_matrix(t):
 st=actor_state(t,'A');az,ez,fw=arm_parameters(t,'A',st,1);_,_,hand=arm_matrices(st,1,az,ez,fw)
 return can_mat(t,st,hand)

def water_drops(t,out):
 # Each droplet has its own birth time, ballistic trajectory, and finite life.
 dt=.115;start=6.15;stop=9.15;life=.73
 for k in range(max(0,int((t-start-life)/dt)-1),int((t-start)/dt)+1):
  birth=start+k*dt
  if birth>stop or birth>t:continue
  age=t-birth
  if age<0 or age>life:continue
  m=get_can_matrix(birth);tip=m@np.array([.67,-.05,0,1],dtype='f4')
  dx=-.26*age+.018*math.sin(k*1.7)
  dy=.03*age-2.0*age*age
  dz=.025*math.sin(k*.9)
  pos=(tip[0]+dx,tip[1]+dy,tip[2]+dz)
  if pos[1]<1.015:continue
  scale=.135*(.8+.2*math.sin(k*1.3)**2)
  item(out,'sphere',T(*pos)@S(scale,scale*1.38,scale),PALETTE['water'],.58)
  if age>.12:
   item(out,'sphere',T(pos[0]+.02,pos[1]+.08,pos[2])@S(.045,.08,.045),(.56,.85,.95),.5)

# bloom sparkles have finite lives and follow the flower rather than decorating
# a frozen frame. They are intentionally small.
def blossom_particles(t,out):
 if not 10.4<t<14.0:return
 for k in range(22):
  birth=10.45+k*.11;age=t-birth
  if age<0 or age>1.05:continue
  a=k*2.399;rr=.22+.43*age
  x=math.cos(a)*rr;y=2.20+age*.75+.12*math.sin(a);z=POT_Z+math.sin(a)*rr*.32
  sc=.035*(math.sin(math.pi*age/1.05)**.7)+.008
  item(out,'sphere',T(x,y,z)@S(sc,sc,sc),(.98,.84,.34),.60)

# Background title cards and subtitles (Arabic RAQM text rendering).
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def overlay_text(text,kind='caption'):
 im=Image.new('RGBA',(W,H),(0,0,0,0));d=ImageDraw.Draw(im)
 sz=35 if kind=='title' else 29
 font=ImageFont.truetype(FONT,int(sz*W/1280),layout_engine=ImageFont.Layout.RAQM)
 bbox=d.textbbox((0,0),text,font=font,direction='rtl',language='ar',stroke_width=0)
 tw=bbox[2]-bbox[0];th=bbox[3]-bbox[1]
 if kind=='title':
  x=int(W*.06);y=int(H*.08);padx=int(23*W/1280);pady=int(14*W/1280)
  d.rounded_rectangle((x,y,x+tw+2*padx,y+th+2*pady),radius=int(18*W/1280),fill=(251,246,220,218),outline=(255,255,255,160),width=2)
  d.text((x+padx,y+pady-bbox[1]),text,font=font,fill=(39,86,72,255),direction='rtl',language='ar')
 else:
  padx=int(22*W/1280);pady=int(12*W/1280);x=(W-tw)//2-padx;y=int(H*.865)-pady
  d.rounded_rectangle((x,y,x+tw+2*padx,y+th+2*pady),radius=int(18*W/1280),fill=(26,47,42,190))
  d.text((x+padx,y+pady-bbox[1]),text,font=font,fill=(255,250,230,255),direction='rtl',language='ar')
 return np.asarray(im)
TEXTS={
 'title':overlay_text('قطرة أمل','title'),
 'sad':overlay_text('الزهرة عطشانة!'),
 'water':overlay_text('خلّينا نسقيها'),
 'bloom':overlay_text('شوفوا شلون أزهرت!'),
 'end':overlay_text('معًا تزهر الحياة')
}
def textopacity(t,key):
 if key=='title':return 1-ease((t-2.2)/.6)
 if key=='sad':return window(t,3.1,3.6,5.0,5.5)
 if key=='water':return window(t,5.85,6.25,8.7,9.15)
 if key=='bloom':return window(t,10.8,11.3,13.4,13.9)
 if key=='end':return window(t,14.65,15.1,17.5,18.1)
 return 0.

def put_text(frame,t):
 # alpha blending a pre-rendered layer; no dependency on network/fonts in video.
 for key,img in TEXTS.items():
  opacity=textopacity(t,key)
  if opacity<=.001:continue
  mask=(img[:,:,3].astype('f4')/255*opacity)[:,:,None]
  # Incoming frame is RGB.
  frame=(frame.astype('f4')*(1-mask)+img[:,:,:3].astype('f4')*mask).clip(0,255).astype('uint8')
 return frame


def render(t,withtext=True):
 objects=list(static);decals=[]
 make_actor(t,'A',objects,decals);make_actor(t,'B',objects,decals)
 make_flower(t,objects);water_drops(t,objects);blossom_particles(t,objects)
 groups={k:[] for k in mesh}
 for key,m,col in objects:
  row=np.empty(20,dtype='f4');row[:16]=np.asarray(m,dtype='f4').T.ravel();row[16:]=col;groups[key].append(row)
 for key,rows in groups.items():
  if rows:
   data=np.asarray(rows,dtype='f4');mesh[key][2].write(data.tobytes())
 # Camera gently shifts to reveal dimensions; this is an actual moving 3D
 # scene, not a zoom used in place of character animation.
 push=window(t,2.4,4.8,12.0,14.5)
 eye=(.36*math.sin(t*.23),5.9-.12*push,18.8-1.35*push);target=(0,2.05+.04*push,.15)
 vp=perspective(25.8,W/H,.1,60)@lookat(eye,target)
 # Directional shadow map.
 ctx.enable(moderngl.DEPTH_TEST);ctx.disable(moderngl.BLEND)
 shadowfbo.use();ctx.viewport=(0,0,1024,1024);shadowfbo.clear(depth=1.0)
 for key,rows in groups.items():
  if rows:mesh[key][4].render(instances=len(rows))
 screen.use();ctx.viewport=(0,0,W,H);screen.clear(0,0,0,1,depth=1.)
 ctx.disable(moderngl.DEPTH_TEST);backvao.render(mode=moderngl.TRIANGLE_STRIP)
 ctx.enable(moderngl.DEPTH_TEST)
 matwrite(mainprog['vp'],vp);mainprog['eyepos'].value=eye
 shadowtex.use(0);mainprog['shadowmap'].value=0
 for key,rows in groups.items():
  if rows:mesh[key][3].render(instances=len(rows))
 # Face and clothing print decals; semi-transparent per-pixel edges.
 ctx.enable(moderngl.BLEND);ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA)
 matwrite(decalprog['vp'],vp)
 for typ,m,which,sad,happy in decals:
  matwrite(decalprog['model'],m)
  if typ=='face':
   for k,texture in enumerate(faces):texture.use(k);decalprog[f'tex{k}'].value=k
   decalprog['sad'].value=sad;decalprog['happy'].value=happy
   times=([1.75,7.65,15.3] if which=='A' else [2.1,8.15,15.75])
   blink=max(1-ease(abs(t-center)/.16) for center in times)
   decalprog['blink'].value=blink
  else:
   texture=shirts['blue' if which=='A' else 'coral']
   for k in range(3):texture.use(k);decalprog[f'tex{k}'].value=k
   decalprog['sad'].value=0.;decalprog['happy'].value=0.;decalprog['blink'].value=0.
  decalvao.render(mode=moderngl.TRIANGLE_STRIP)
 ctx.disable(moderngl.BLEND)
 ctx.copy_framebuffer(resolved,screen)
 data=resolved.read(components=3,alignment=1)
 rgb=np.frombuffer(data,np.uint8).reshape(H,W,3)[::-1].copy()
 if withtext:rgb=put_text(rgb,t)
 return rgb

if '--samples' in sys.argv:
 ts=[0.,1.3,2.9,4.2,5.6,6.8,8.1,9.5,10.9,12.1,14.5,16.6]
 for i,t in enumerate(ts):
  fr=render(t);Image.fromarray(fr).save(PRE/f'{i:02d}_{t:.2f}.png');print('SAMPLE',i,t,flush=True)
 tw,th=320,180;sheet=Image.new('RGB',(tw*3,(th+25)*4),'#17201d');d=ImageDraw.Draw(sheet)
 for i,t in enumerate(ts):
  im=Image.open(PRE/f'{i:02d}_{t:.2f}.png').resize((tw,th),Image.Resampling.LANCZOS);x=(i%3)*tw;y=(i//3)*(th+25)
  sheet.paste(im,(x,y));d.text((x+8,y+th+3),f'{t:.2f} s',fill='white')
 sheet.save(PRE/'overview.jpg',quality=91)
 sys.exit(0)

# ---- Original local soundtrack and synchronized toy-like effects ----------
def make_soundtrack(path):
 sr=48000;n=int(DURATION*sr);mix=np.zeros((n,2),np.float32)
 rand=np.random.default_rng(8041)
 def add(sig,start,pan=0.):
  i=max(0,int(start*sr));k=min(len(sig),n-i)
  if k<=0:return
  # Constant-power panning.
  angle=(clamp(pan,-1,1)+1)*math.pi/4
  mix[i:i+k,0]+=sig[:k]*math.cos(angle)
  mix[i:i+k,1]+=sig[:k]*math.sin(angle)
 def midi(m):return 440.*2**((m-69)/12)
 def pluck(note,start,dur=.9,amp=.035,pan=0.,soft=False):
  length=min(dur,DURATION-start)
  if length<=0:return
  q=np.arange(int(length*sr),dtype='f4')/sr;f=midi(note)
  attack=(1-np.exp(-q*95.0));decay=np.exp(-q*(3.2 if soft else 4.2))
  tone=(np.sin(2*np.pi*f*q)+.22*np.sin(2*np.pi*f*2*q)*np.exp(-q*3)+.07*np.sin(2*np.pi*f*3.01*q)*np.exp(-q*5))
  # A quiet detuned component softens the synthesized sound.
  tone+=.12*np.sin(2*np.pi*f*1.002*q)
  add((amp*attack*decay*tone).astype('f4'),start,pan)
 def pad(note,start,dur=2.35,amp=.009,pan=0.):
  length=min(dur,DURATION-start)
  if length<=0:return
  q=np.arange(int(length*sr),dtype='f4')/sr;f=midi(note)
  env=np.minimum(1,q/.20)*np.minimum(1,(length-q)/.32)
  tone=np.sin(2*np.pi*f*q)+.14*np.sin(2*np.pi*f*2.01*q)
  add((amp*env*tone).astype('f4'),start,pan)
 def click(start,pan=0.):
  q=np.arange(int(.095*sr),dtype='f4')/sr
  noise=rand.normal(0,1,len(q)).astype('f4')
  sig=.013*noise*np.exp(-q*60)+.025*np.sin(2*np.pi*(240*q-450*q*q))*np.exp(-q*34)
  add(sig,start,pan)
 def drop(start,pan=0.):
  q=np.arange(int(.13*sr),dtype='f4')/sr
  # Falling pitch gives each soft droplet a distinct tiny "plip".
  phase=2*np.pi*(880*q-1150*q*q)
  sig=.018*np.sin(phase)*np.exp(-q*35)+.004*rand.normal(0,1,len(q)).astype('f4')*np.exp(-q*45)
  add(sig,start,pan)
 chords=[[60,64,67],[57,60,64],[53,57,60],[55,59,62],
         [60,64,67],[55,59,62],[53,57,60],[60,64,67]]
 pattern=[0,None,1,2,1,None,2,0]
 for bar,chord in enumerate(chords):
  start=bar*2.4
  if start>=DURATION:break
  for k,note in enumerate(chord):pad(note-12,start,2.30,.009,(-.5+.5*k))
  pluck(chord[0]-12,start,1.25,.030,-.30,True)
  for j,idx in enumerate(pattern):
   if idx is not None:
    note=chord[idx]+12+(12 if j==6 and bar in [4,7] else 0)
    pluck(note,start+j*.30,.85,.032,(-.35 if j%2==0 else .35))
 for t in [.44,1.02,1.62,2.22,2.65]:
  click(t,-.48);click(t+.045,.48)
 for j in range(9):drop(6.25+j*.345,-.08)
 # A short bright rising flourish accompanies the plant's recovery.
 for j,note in enumerate([72,76,79,84,88]):pluck(note,10.55+j*.22,1.15,.042,.12*math.sin(j))
 # Ending resolves on a warm chord rather than stopping mid-phrase.
 for j,note in enumerate([72,76,79,84]):pluck(note,16.85+j*.11,1.1,.036,.4*(j%2)-.2)
 fade_in=np.minimum(1.,np.arange(n,dtype='f4')/(sr*.12))
 fade_out=np.minimum(1.,(n-1-np.arange(n,dtype='f4'))/(sr*.60))
 mix*=np.minimum(fade_in,fade_out)[:,None]
 peak=float(np.max(np.abs(mix)))
 if peak>0:mix*=.68/peak
 pcm=(np.clip(mix,-1,1)*32767).astype('<i2')
 with wave.open(str(path),'wb') as w:
  w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr);w.writeframes(pcm.tobytes())
 print('Audio synthesized locally:',DURATION,'seconds; peak',peak,flush=True)

# Make the requested original still from exactly the same 3D set and actors.
Image.fromarray(render(0.,withtext=False)).save(IMAGE_PATH,format='PNG',optimize=True)
print('Saved original image:',IMAGE_PATH,flush=True)

work=Path('/tmp/lego_local_render');work.mkdir(parents=True,exist_ok=True)
silent=work/'silent.mp4';audio=work/'music.wav'
make_soundtrack(audio)
ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
cmd=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
     '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','18',
     '-pix_fmt','yuv420p','-movflags','+faststart',str(silent)]
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
start=time.time();total=FPS*DURATION
for f in range(total):
 frame=render(f/FPS,withtext=True);proc.stdin.write(frame.tobytes())
 if f%48==0:print('Render',f,'/',total,'elapsed',round(time.time()-start,1),'s',flush=True)
proc.stdin.close();err=proc.stderr.read().decode();rc=proc.wait()
if rc:raise RuntimeError('Video encoder error: '+err)
cmd=[ffmpeg,'-y','-loglevel','error','-i',str(silent),'-i',str(audio),'-map','0:v:0','-map','1:a:0',
     '-c:v','copy','-c:a','aac','-b:a','192k','-t',str(DURATION),'-movflags','+faststart',str(VIDEO_PATH)]
r=subprocess.run(cmd,capture_output=True,text=True)
if r.returncode:raise RuntimeError('Muxing failed: '+r.stderr)
# Previous user request was to clean unnecessary audio and intermediate video;
# only the requested final MP4 and original still remain in the workspace.
silent.unlink(missing_ok=True);audio.unlink(missing_ok=True)
try:work.rmdir()
except OSError:pass
print('DONE',VIDEO_PATH,'bytes',VIDEO_PATH.stat().st_size,'elapsed',round(time.time()-start,1),'s',flush=True)
