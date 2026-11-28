"""Small procedural 3D bird: grounded, then smoothly takes flight ahead."""
from __future__ import annotations
from math import cos,exp,pi,sin
import numpy as np
import moderngl
from .geometry import MeshBuilder
from .world_renderer import _matrix_bytes

VERT='''#version 330
uniform mat4 u_viewproj;uniform vec3 u_position;uniform float u_heading;
uniform float u_flap;uniform float u_spread;
in vec3 in_pos;in vec3 in_normal;in vec3 in_color;in float in_part;
out vec3 v_normal;out vec3 v_color;out vec3 v_world;
void main(){
 vec3 p=in_pos,n=in_normal;
 if(in_part>9.5){
   float side=in_part>10.5 ? 1.0 : -1.0;
   p.y*=u_spread;
   float a=side*u_flap;float c=cos(a),s=sin(a);
   p.yz=mat2(c,s,-s,c)*p.yz;n.yz=mat2(c,s,-s,c)*n.yz;
 }
 float c=cos(u_heading),s=sin(u_heading);
 mat3 R=mat3(c,s,0.,-s,c,0.,0.,0.,1.);
 v_world=R*p+u_position;v_normal=R*n;v_color=in_color;
 gl_Position=u_viewproj*vec4(v_world,1.);
}
'''
FRAG='''#version 330
in vec3 v_normal;in vec3 v_color;in vec3 v_world;uniform vec3 u_camera;out vec4 out_color;
void main(){float light=.62+.6*max(dot(normalize(v_normal),normalize(vec3(-.35,-.32,.88))),0.);
 vec3 color=v_color*light;float fog=smoothstep(22.,36.,length(v_world-u_camera));
 out_color=vec4(mix(color,vec3(.73,.80,.74),fog),1.);}
'''


def bird_position(t):
    if t<=1.4:return (2.4,.55,.068)
    s=t-1.4
    # Acceleration and lift begin with zero derivative at take-off.
    forward=1.42*(s-(1-exp(-2.0*s))/2.0)
    height=1.75*(1-exp(-.75*s))**2
    return (2.4+forward,.55+.22*(1-cos(.6*s)),.068+height+.05*sin(3*s)*(1-exp(-s)))


class BirdRenderer:
    def __init__(self,ctx):
        self.ctx=ctx;self.time=0.;self.prog=ctx.program(vertex_shader=VERT,fragment_shader=FRAG)
        m=MeshBuilder()
        m.ellipsoid((0,0,0),(.105,.052,.055),(.25,.34,.39),4,7,10)
        m.ellipsoid((.085,0,.025),(.045,.042,.042),(.31,.39,.42),4,6,8)
        m.ellipsoid((.125,0,.015),(.025,.018,.012),(.70,.48,.20),4,5,6)
        # Wings are actual 3D triangles; their y-z rotation is driven in shader.
        for side,part in ((-1,10),(1,11)):
            p=[(-.035,side*.03,.015),(-.11,side*.20,.025),(.04,side*.14,.015),(.04,side*.035,.018)]
            m.add(p,[(0,0,1)]*4,[0,1,2,0,2,3],(.22,.30,.34),part)
        # Tail fan.
        m.add([(-.075,-.035,0),(-.20,-.08,.015),(-.20,.08,.015),(-.075,.035,0)],
              [(0,0,1)]*4,[0,1,2,0,2,3],(.20,.28,.31),4)
        vertices,indices=m.build();self.vbo=ctx.buffer(vertices.tobytes());self.ibo=ctx.buffer(indices.tobytes())
        self.vao=ctx.vertex_array(self.prog,[(self.vbo,'3f 3f 3f 1f','in_pos','in_normal','in_color','in_part')],self.ibo,index_element_size=4)

    def set_time(self,time):self.time=float(time)

    def draw(self,vp,pose):
        t=self.time;in_air=max(0.,min(1.,(t-1.4)/.6))
        in_air=in_air*in_air*(3-2*in_air)
        self.prog['u_viewproj'].write(_matrix_bytes(vp));self.prog['u_camera'].value=tuple(pose.position)
        self.prog['u_position'].value=bird_position(t);self.prog['u_heading'].value=.08
        self.prog['u_flap'].value=in_air*(.20+.72*sin(2*pi*3.5*t))
        self.prog['u_spread'].value=.35+.65*in_air
        self.vao.render(mode=moderngl.TRIANGLES)

    def release(self):
        for o in (self.vao,self.vbo,self.ibo,self.prog):o.release()


class SceneExtras:
    def __init__(self,human,bird):self.human=human;self.bird=bird
    def draw(self,vp,pose):self.human.draw(vp,pose);self.bird.draw(vp,pose)
    def draw_shadow(self,vp):self.human.draw_shadow(vp)
