"""GPU 4-weight skinning for HumanIKRig; caller owns the world renderer."""
from __future__ import annotations
import numpy as np
import moderngl
from .gltf_asset import GLB
from .human_rig import HumanFrame
from .world_renderer import _matrix_bytes

HUMAN_VERT='''#version 330
uniform mat4 u_viewproj;uniform mat4 u_model;uniform mat4 u_joints[JOINT_COUNT];
in vec3 in_pos;in vec3 in_normal;in vec2 in_uv;in vec4 in_joint;in vec4 in_weight;
out vec3 v_world;out vec3 v_normal;out vec2 v_uv;
void main(){
 ivec4 j=ivec4(in_joint+.5);
 mat4 skin=u_joints[j.x]*in_weight.x+u_joints[j.y]*in_weight.y+
           u_joints[j.z]*in_weight.z+u_joints[j.w]*in_weight.w;
 vec4 p=u_model*skin*vec4(in_pos,1.0);
 v_world=p.xyz;v_normal=normalize(mat3(u_model*skin)*in_normal);v_uv=in_uv;
 gl_Position=u_viewproj*p;
}
'''
HUMAN_FRAG='''#version 330
uniform sampler2D u_texture;uniform vec3 u_camera;
in vec3 v_world;in vec3 v_normal;in vec2 v_uv;out vec4 out_color;
void main(){
 vec3 albedo=texture(u_texture,v_uv).rgb;
 vec3 n=normalize(v_normal);vec3 sun=normalize(vec3(-.35,-.32,.88));
 float diffuse=max(dot(n,sun),0.0);
 vec3 col=albedo*(vec3(.61,.65,.61)+vec3(.58,.52,.43)*diffuse);
 col+=pow(max(dot(reflect(-sun,n),normalize(u_camera-v_world)),0.0),36.0)*vec3(.07,.065,.055);
 float fog=smoothstep(22.0,36.0,length(v_world-u_camera));col=mix(col,vec3(.73,.80,.74),fog);
 out_color=vec4(clamp(col,0.0,1.0),1.0);
}
'''
BLOB_VERT='''#version 330
uniform mat4 u_viewproj;uniform vec3 u_center;uniform vec2 u_radius;in vec2 in_corner;
out vec2 v_corner;
void main(){v_corner=in_corner;vec3 p=u_center+vec3(in_corner*u_radius,0.0);
 gl_Position=u_viewproj*vec4(p,1.0);}
'''
BLOB_FRAG='''#version 330
uniform float u_opacity;in vec2 v_corner;out vec4 out_color;
void main(){float a=(1.0-smoothstep(.05,1.,length(v_corner)))*u_opacity;
 if(a<.005)discard;out_color=vec4(.10,.13,.10,a);}
'''


def projected_height(pose, point, fov_y: float, screen_h: int) -> float:
    """How tall (in pixels) a 1.75 m figure at ``point`` would be."""
    from .projection import project
    top = project((point[0], point[1], point[2] + 0.9), pose, 1, screen_h, fov_y)
    bottom = project((point[0], point[1], point[2] - 0.9), pose, 1, screen_h, fov_y)
    if top is None or bottom is None:
        return 0.0
    return abs(float(top[1]) - float(bottom[1]))


class HumanRenderer:
    def __init__(self,ctx,asset: GLB):
        self.ctx=ctx;self.asset=asset;self.frame:HumanFrame|None=None
        if not 1<=len(asset.joints)<=128:raise ValueError('Unsupported joint count')
        vertex_shader=HUMAN_VERT.replace('JOINT_COUNT',str(len(asset.joints)))
        self.prog=ctx.program(vertex_shader=vertex_shader,fragment_shader=HUMAN_FRAG)
        vertices=np.ascontiguousarray(np.concatenate([asset.positions,asset.normals,asset.uv,
                                                       asset.vertex_joints,asset.weights],axis=1),dtype='f4')
        self.vbo=ctx.buffer(vertices.tobytes());self.ibo=ctx.buffer(asset.indices.astype('u4').tobytes())
        self.vao=ctx.vertex_array(self.prog,[(self.vbo,'3f 3f 2f 4f 4f',
                        'in_pos','in_normal','in_uv','in_joint','in_weight')],self.ibo,index_element_size=4)
        image=asset.texture;self.tex=ctx.texture(image.size,3,image.tobytes(),alignment=1)
        self.tex.build_mipmaps();self.tex.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        self.tex.repeat_x=True;self.tex.repeat_y=True
        self.shadow=ctx.program(vertex_shader=BLOB_VERT,fragment_shader=BLOB_FRAG)
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],dtype='f4')
        self.svbo=ctx.buffer(corners.tobytes());self.sibo=ctx.buffer(np.array([0,1,2,0,2,3],dtype='u4').tobytes())
        self.svao=ctx.vertex_array(self.shadow,[(self.svbo,'2f','in_corner')],self.sibo,index_element_size=4)

    def set_frame(self,frame:HumanFrame):self.frame=frame

    def draw(self,vp,pose):
        if self.frame is None:raise ValueError('set a human frame before rendering')
        self.prog['u_viewproj'].write(_matrix_bytes(vp))
        self.prog['u_model'].write(_matrix_bytes(self.frame.model))
        self.prog['u_joints'].write(np.asarray(self.frame.skin,dtype='f4').transpose(0,2,1).tobytes())
        self.prog['u_camera'].value=tuple(pose.position)
        self.tex.use(0);self.prog['u_texture'].value=0
        self.vao.render(mode=moderngl.TRIANGLES)

    def draw_shadow(self,vp):
        f=self.frame
        if f is None:return
        self.shadow['u_viewproj'].write(_matrix_bytes(vp))
        p=f.body.root.position
        self.shadow['u_center'].value=(p[0]+.14,p[1]+.07,.023)
        self.shadow['u_radius'].value=(.55,.28)
        self.shadow['u_opacity'].value=.22;self.svao.render()
        for side in ('left','right'):
            p=f.ankle_world[side]
            self.shadow['u_center'].value=(p[0],p[1],.024)
            self.shadow['u_radius'].value=(.19,.105)
            self.shadow['u_opacity'].value=.23 if f.body.planted[side] else .09
            self.svao.render()

    def release(self):
        for obj in (self.vao,self.vbo,self.ibo,self.tex,self.prog,self.svao,self.svbo,self.sibo,self.shadow):obj.release()
