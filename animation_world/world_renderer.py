"""Offscreen 3D renderer for the park. Requires ModernGL + EGL.

All visible props are genuine depth-tested meshes in one Z-up coordinate
system. Ground shadows are deliberately inexpensive soft blob approximations,
not ray-traced shadow maps; this is a stylized real-time look.
"""
from __future__ import annotations
from collections import defaultdict
from math import sqrt
import numpy as np
import moderngl
from PIL import Image
from .camera import CameraPose
from .environment import EnvironmentItem
from .geometry import environment_mesh
from .projection import perspective,view_matrix

VERTEX='''#version 330
uniform mat4 u_viewproj;
in vec3 in_pos; in vec3 in_normal; in vec3 in_color; in float in_mat;
out vec3 v_world; out vec3 v_normal; out vec3 v_color; out float v_mat;
void main() { v_world=in_pos;v_normal=in_normal;v_color=in_color;v_mat=in_mat;
 gl_Position=u_viewproj*vec4(in_pos,1.0); }
'''
FRAGMENT='''#version 330
in vec3 v_world; in vec3 v_normal; in vec3 v_color; in float v_mat;
uniform vec3 u_camera; uniform vec3 u_lights[4]; uniform int u_light_count;
out vec4 out_color;
float hash21(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
void main(){
 vec3 normal=normalize(v_normal); vec3 sun=normalize(vec3(-0.35,-0.32,0.88));
 float diffuse=max(dot(normal,sun),0.0);
 vec3 color=v_color;
 if(v_mat<.5){
   float noise=hash21(floor(v_world.xy*14.0));
   color*=.965+noise*.075;
 } else if(v_mat<1.5){
   vec2 p=v_world.xy;float row=floor(p.y/.47);
   float sx=abs(fract(p.x/.78+mod(row,2.0)*.5)-.5);
   float sy=abs(fract(p.y/.47)-.5);
   float seam=max(smoothstep(.47,.495,sx),smoothstep(.47,.495,sy));
   color*=mix(1.02,.80,seam);
   color*=.96+.08*hash21(floor(p*9.0));
 } else if(v_mat<2.5){
   color*=.96+.08*hash21(floor(v_world.xz*9.0)+floor(v_world.y*9.0));
 } else if(v_mat>5.5){
   color*=.89+.20*hash21(floor(vec2(v_world.x*12.0+v_world.y*7.0,v_world.z*4.0)));
 }
 vec3 ambient=vec3(.59,.64,.57);
 vec3 lighting=ambient + diffuse*vec3(.60,.54,.43);
 for(int i=0;i<4;i++){
   if(i>=u_light_count)break;
   vec3 l=u_lights[i]-v_world;float dist=length(l);
   float lam=max(dot(normal,normalize(l)),0.0);
   lighting+=vec3(1.0,.67,.32)*lam*(.45/(1.0+dist*dist));
 }
 color*=lighting;
 if(v_mat>2.5 && v_mat<3.5)color=mix(color,vec3(1.0,.82,.49),.8);
 float fog=smoothstep(22.0,36.0,length(v_world-u_camera));
 color=mix(color,vec3(.73,.80,.74),fog);
 out_color=vec4(clamp(color,0.0,1.0),1.0);
}
'''
SKY_VERT='''#version 330
out vec2 v_uv;
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);v_uv=p;
 gl_Position=vec4(p*2.0-1.0,0.9999,1.0);}
'''
SKY_FRAG='''#version 330
in vec2 v_uv;out vec4 out_color;uniform mat4 u_inverse_viewproj;uniform vec3 u_camera;
void main(){
 vec2 ndc=v_uv*2.0-1.0;vec4 farp=u_inverse_viewproj*vec4(ndc,1.0,1.0);
 vec3 ray=normalize(farp.xyz/farp.w-u_camera);
 float h=clamp(ray.z*.9+.07,0.0,1.0);
 vec3 col=mix(vec3(.75,.82,.76),vec3(.42,.62,.70),pow(h,.62));
 vec3 sun=normalize(vec3(-.35,-.32,.88));
 float sd=max(dot(ray,sun),0.0);
 col+=vec3(.18,.13,.06)*pow(sd,20.0)+vec3(.30,.24,.14)*pow(sd,750.0);
 out_color=vec4(clamp(col,0.0,1.0),1.0);
}
'''
SHADOW_VERT='''#version 330
uniform mat4 u_viewproj;in vec3 in_pos;in vec2 in_uv;in float in_opacity;
out vec2 v_uv;out float v_opacity;
void main(){v_uv=in_uv;v_opacity=in_opacity;gl_Position=u_viewproj*vec4(in_pos,1.0);}
'''
SHADOW_FRAG='''#version 330
in vec2 v_uv;in float v_opacity;out vec4 out_color;
void main(){float r=length(v_uv);float alpha=(1.0-smoothstep(.08,1.0,r))*v_opacity;
 if(alpha<.005)discard;out_color=vec4(.12,.16,.11,alpha);}
'''


def _matrix_bytes(m):return np.asarray(m,dtype='f4').T.tobytes()


def _shadow_data(items):
    # Actual world-positioned horizontal elliptical contact shadows, explicitly
    # an approximation; their positions don't track the camera.
    vertices=[];indices=[]
    for item in items:
        x,y,_=item.position
        if item.kind=='tree':rx,ry,opacity,dx,dy=1.1,.70,.23,.44,.22
        elif item.kind=='bench':rx,ry,opacity,dx,dy=.90,.38,.22,.12,.08
        elif item.kind=='lamp':rx,ry,opacity,dx,dy=.31,.22,.25,.16,.07
        elif item.kind=='shrub':rx,ry,opacity,dx,dy=item.scale[0]*.9,item.scale[1]*.55,.22,.08,.04
        else:continue
        x+=dx;y+=dy;z=.020
        base=len(vertices)
        for (xx,yy,u,v) in [(x-rx,y-ry,-1,-1),(x+rx,y-ry,1,-1),
                             (x+rx,y+ry,1,1),(x-rx,y+ry,-1,1)]:
            vertices.append((xx,yy,z,u,v,opacity))
        indices.extend((base,base+1,base+2,base,base+2,base+3))
    if not vertices:return np.zeros((0,6),np.float32),np.zeros(0,np.uint32)
    return np.asarray(vertices,np.float32),np.asarray(indices,np.uint32)


class WorldRenderer:
    def __init__(self,width: int,height: int,fov_y: float=46,samples: int=1):
        if width<=0 or height<=0:raise ValueError('invalid framebuffer size')
        self.width,self.height,self.fov_y=width,height,fov_y
        self.ctx=moderngl.create_standalone_context(require=330,backend='egl')
        if samples not in (1,2,4,8) or samples>self.ctx.max_samples:
            raise ValueError(f'unsupported MSAA sample count: {samples}')
        self.program=self.ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
        self.sky=self.ctx.program(vertex_shader=SKY_VERT,fragment_shader=SKY_FRAG)
        self.sky_vao=self.ctx.vertex_array(self.sky,[])
        self.shadow=self.ctx.program(vertex_shader=SHADOW_VERT,fragment_shader=SHADOW_FRAG)
        self.color=self.ctx.texture((width,height),4,dtype='f1')
        self.msaa_color=None;self.resolve_fbo=None
        if samples>1:
            self.msaa_color=self.ctx.renderbuffer((width,height),components=4,samples=samples)
            self.depth=self.ctx.depth_renderbuffer((width,height),samples=samples)
            self.fbo=self.ctx.framebuffer([self.msaa_color],self.depth)
            self.resolve_fbo=self.ctx.framebuffer([self.color])
        else:
            self.depth=self.ctx.depth_renderbuffer((width,height))
            self.fbo=self.ctx.framebuffer([self.color],self.depth)
        self.chunks={}
        self.extra_drawers=[]

    def _upload(self,items):
        vertices,indices=environment_mesh(items)
        vbo=self.ctx.buffer(vertices.tobytes());ibo=self.ctx.buffer(indices.tobytes())
        vao=self.ctx.vertex_array(self.program,[(vbo,'3f 3f 3f 1f','in_pos','in_normal','in_color','in_mat')],ibo,index_element_size=4)
        sv,si=_shadow_data(items)
        if len(si):
            sb=self.ctx.buffer(sv.tobytes());sib=self.ctx.buffer(si.tobytes())
            sva=self.ctx.vertex_array(self.shadow,[(sb,'3f 2f 1f','in_pos','in_uv','in_opacity')],sib,index_element_size=4)
            shadows=(sva,sb,sib)
        else:shadows=()
        return (vao,vbo,ibo,*shadows)

    def update_environment(self,items: tuple[EnvironmentItem,...]):
        groups=defaultdict(list)
        for item in items:groups[int(item.id.split(':',1)[0])].append(item)
        for key in tuple(self.chunks):
            if key not in groups:
                for obj in self.chunks.pop(key):obj.release()
        for key in sorted(groups):
            if key not in self.chunks:self.chunks[key]=self._upload(tuple(groups[key]))

    def render(self,pose: CameraPose,items: tuple[EnvironmentItem,...],
               lights: tuple=(), extra=None) -> bytes:
        self.update_environment(items)
        ctx=self.ctx;self.fbo.use();ctx.viewport=(0,0,self.width,self.height)
        self.fbo.clear(.73,.80,.74,1.0,depth=1.0)
        vp=perspective(self.fov_y,self.width/self.height,.08,100)@view_matrix(pose)
        ctx.disable(moderngl.DEPTH_TEST|moderngl.BLEND)
        self.sky['u_inverse_viewproj'].write(_matrix_bytes(np.linalg.inv(vp)))
        self.sky['u_camera'].value=tuple(pose.position)
        self.sky_vao.render(mode=moderngl.TRIANGLES,vertices=3)
        ctx.enable(moderngl.DEPTH_TEST);ctx.depth_func='<='
        self.program['u_viewproj'].write(_matrix_bytes(vp))
        self.program['u_camera'].value=tuple(pose.position)
        arr=list(lights[:4])+[(0.,0.,-1000.)]*max(0,4-len(lights))
        self.program['u_lights'].write(np.asarray(arr,dtype='f4').tobytes())
        self.program['u_light_count'].value=min(len(lights),4)
        for parts in self.chunks.values():parts[0].render()
        if extra is not None:extra.draw(vp,pose)
        # Shadows are world-anchored quads, blending over the ground.
        ctx.enable(moderngl.BLEND);ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA)
        ctx.depth_mask=False
        self.shadow['u_viewproj'].write(_matrix_bytes(vp))
        for parts in self.chunks.values():
            if len(parts)>3:parts[3].render()
        if extra is not None and hasattr(extra,'draw_shadow'):extra.draw_shadow(vp)
        ctx.depth_mask=True;ctx.disable(moderngl.BLEND)
        if self.resolve_fbo is not None:
            self.ctx.copy_framebuffer(self.resolve_fbo,self.fbo)
            source=self.resolve_fbo
        else:source=self.fbo
        raw=source.read(components=3,alignment=1)
        return np.frombuffer(raw,dtype=np.uint8).reshape(self.height,self.width,3)[::-1].copy().tobytes()

    def image(self,pose,items,lights=(),extra=None):
        return Image.frombytes('RGB',(self.width,self.height),self.render(pose,items,lights,extra))

    def release(self):
        for parts in self.chunks.values():
            for obj in parts:obj.release()
        for obj in (self.sky_vao,self.program,self.sky,self.shadow,self.color,self.depth,self.fbo):obj.release()
        if self.resolve_fbo is not None:self.resolve_fbo.release()
        if self.msaa_color is not None:self.msaa_color.release()
        self.ctx.release()
