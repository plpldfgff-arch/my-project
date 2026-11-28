"""Minimal, explicit glTF 2.0 loader for the film's pinned CC0 GLB.

Supports this file's embedded buffers/images, float tracks, STEP/LINEAR, and
4-weight skin. Not a general glTF importer (e.g. no sparse or cubic tracks).
"""
from __future__ import annotations
from bisect import bisect_right
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
from urllib.request import Request,urlopen
import numpy as np
from PIL import Image

ASSET_URL='https://grab3d.com/dl/man-rigged/man-rigged.glb'
ASSET_PATH=Path('/tmp/animation_world_assets/casual_human.glb')
# Pin the bytes used by the movie: a changed upstream asset must be inspected.
ASSET_SHA256='c41f2bfc62b03a8dd8fbae37d201d4c73bba3806678984c6895f59a7cbf22c4f'


def ensure_asset(path: Path=ASSET_PATH)->Path:
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        req=Request(ASSET_URL,headers={'User-Agent':'AnimationWorldResearch/1.0'})
        with urlopen(req,timeout=90) as response: data=response.read()
        if sha256(data).hexdigest()!=ASSET_SHA256:
            raise ValueError('Upstream model checksum differs; inspect before use')
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest()!=ASSET_SHA256:
        raise ValueError('Model checksum does not match the pinned file')
    return path


def qnormalize(q):
    q=np.asarray(q,dtype=float);n=np.linalg.norm(q)
    if n<1e-14:raise ValueError('zero quaternion')
    return q/n


def qmatrix(q):
    x,y,z,w=qnormalize(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype=float)


def qslerp(a,b,t):
    a=qnormalize(a);b=qnormalize(b);dot=float(np.dot(a,b))
    if dot<0:b=-b;dot=-dot
    if dot>.9995:return qnormalize(a*(1-t)+b*t)
    theta=np.arccos(np.clip(dot,-1,1));st=np.sin(theta)
    return a*(np.sin((1-t)*theta)/st)+b*(np.sin(t*theta)/st)


def rotation_of(m):
    # Matrices in this file have uniform armature scale; polar decomposition
    # avoids mistaking that scale for a rotation when solving IK.
    u,_,vh=np.linalg.svd(np.asarray(m)[:3,:3]);r=u@vh
    if np.linalg.det(r)<0:u[:,-1]*=-1;r=u@vh
    return r


def rotation_between(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    c=float(np.clip(np.dot(a,b),-1.,1.));v=np.cross(a,b)
    if c>1-1e-12:return np.eye(3)
    if c< -1+1e-10:
        helper=np.array([1.,0,0]) if abs(a[0])<.9 else np.array([0.,1,0])
        axis=np.cross(a,helper);axis/=np.linalg.norm(axis)
        return 2*np.outer(axis,axis)-np.eye(3)
    k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    return np.eye(3)+k+k@k/(1+c)


class GLB:
    def __init__(self,path: Path):
        data=Path(path).read_bytes();magic,version,total=struct.unpack_from('<4sII',data,0)
        if magic!=b'glTF' or version!=2 or total!=len(data):raise ValueError('Not a valid GLB 2.0')
        n,typ=struct.unpack_from('<I4s',data,12)
        if typ!=b'JSON':raise ValueError('Missing GLB JSON chunk')
        self.doc=json.loads(data[20:20+n]);off=20+n
        length,typ=struct.unpack_from('<I4s',data,off)
        if typ!=b'BIN\x00':raise ValueError('Missing embedded buffer')
        self.bin=memoryview(data)[off+8:off+8+length]
        self.nodes=self.doc['nodes'];self.parents={}
        for i,node in enumerate(self.nodes):
            for child in node.get('children',[]):self.parents[child]=i
        self.order=[]
        def visit(i):
            self.order.append(i)
            for child in self.nodes[i].get('children',[]):visit(child)
        for i in range(len(self.nodes)):
            if i not in self.parents:visit(i)
        self.children=self._build_children()
        self.by_name={node.get('name',''):i for i,node in enumerate(self.nodes)}
        self.skin=self.doc['skins'][0];self.joints=self.skin['joints']
        self.inverse_bind=self.accessor(self.skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
        self.base_t=np.asarray([n.get('translation',[0,0,0]) for n in self.nodes],dtype=float)
        self.base_q=np.asarray([n.get('rotation',[0,0,0,1]) for n in self.nodes],dtype=float)
        self.base_s=np.asarray([n.get('scale',[1,1,1]) for n in self.nodes],dtype=float)
        if any('matrix' in n for n in self.nodes):raise ValueError('matrix nodes not supported')
        self.rest_r=np.asarray([qmatrix(q) for q in self.base_q])
        self.rest_globals=self.globals(self.base_t,self.rest_r,self.base_s)
        self._clips={}
        for clip in self.doc.get('animations',[]):
            tracks=[];duration=0.
            for channel in clip['channels']:
                sampler=clip['samplers'][channel['sampler']]
                times=self.accessor(sampler['input']).reshape(-1).astype(float)
                values=self.accessor(sampler['output']).astype(float)
                kind=sampler.get('interpolation','LINEAR')
                if kind not in ('LINEAR','STEP'):raise ValueError('unsupported interpolation')
                tracks.append((channel['target']['node'],channel['target']['path'],times,values,kind))
                duration=max(duration,float(times[-1]))
            self._clips[clip.get('name','')]=(tracks,duration)
        prim=self.doc['meshes'][0]['primitives'][0]
        attrs=prim['attributes'];self.positions=self.accessor(attrs['POSITION']).astype(np.float32)
        self.normals=self.accessor(attrs['NORMAL']).astype(np.float32)
        self.uv=self.accessor(attrs['TEXCOORD_0']).astype(np.float32)
        self.vertex_joints=self.accessor(attrs['JOINTS_0']).astype(np.float32)
        self.weights=self.accessor(attrs['WEIGHTS_0']).astype(np.float32)
        self.weights/=np.maximum(self.weights.sum(axis=1,keepdims=True),1e-8)
        self.repaired_shoe_weights=self._repair_shoe_weights()
        self.indices=self.accessor(prim['indices']).reshape(-1).astype(np.uint32)
        tex_index=self.doc['materials'][prim.get('material',0)]['pbrMetallicRoughness']['baseColorTexture']['index']
        image_idx=self.doc['textures'][tex_index]['source']
        image=self.doc['images'][image_idx];view=self.doc['bufferViews'][image['bufferView']]
        start=view.get('byteOffset',0);img=Image.open(BytesIO(self.bin[start:start+view['byteLength']])).convert('RGB')
        if max(img.size)>2048:img.thumbnail((2048,2048),Image.Resampling.LANCZOS)
        self.texture=img

    def _repair_shoe_weights(self):
        """Blend sole influence off shin and onto foot for this specific asset.

        Its auto-rig assigns the underside of the shoe substantial lower-leg
        weights, which makes an otherwise anchored sole deform below the floor.
        Only existing foot slots are adjusted; upper ankle is smoothly faded.
        This is not a general automatic skin-weight painting algorithm.
        """
        changed=0
        for side,sign in (('Left',1),('Right',-1)):
            leg=float(self.joints.index(self.by_name[side+'Leg']))
            foot=float(self.joints.index(self.by_name[side+'Foot']))
            u=np.clip((.16-self.positions[:,1])/.12,0,1)
            factor=u*u*(3-2*u)
            factor*=((self.positions[:,0]*sign)>.03)
            foot_mask=(self.vertex_joints==foot)&(self.weights>1e-8)
            has_foot=np.any(foot_mask,axis=1)
            foot_slot=np.argmax(foot_mask,axis=1)
            for k in range(4):
                rows=np.where((factor>0)&has_foot&(self.vertex_joints[:,k]==leg)&(self.weights[:,k]>1e-8))[0]
                if len(rows)==0:continue
                amount=self.weights[rows,k]*factor[rows]
                self.weights[rows,k]-=amount
                self.weights[rows,foot_slot[rows]]+=amount
                changed+=int(np.count_nonzero(amount>1e-8))
        self.weights/=np.maximum(self.weights.sum(axis=1,keepdims=True),1e-8)
        return changed

    def accessor(self,index):
        a=self.doc['accessors'][index]
        if 'sparse' in a or 'bufferView' not in a:raise ValueError('sparse/unbacked accessor not supported')
        view=self.doc['bufferViews'][a['bufferView']]
        if view.get('buffer',0)!=0:raise ValueError('external buffer not supported')
        comp={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
        dtype=np.dtype('<'+{5120:'i1',5121:'u1',5122:'i2',5123:'u2',5125:'u4',5126:'f4'}[a['componentType']])
        stride=view.get('byteStride',dtype.itemsize*comp)
        offset=view.get('byteOffset',0)+a.get('byteOffset',0)
        return np.ndarray((a['count'],comp),dtype=dtype,buffer=self.bin,offset=offset,
                          strides=(stride,dtype.itemsize)).copy()

    def _local_matrix(self,translation,rotations,scale,i):
        """TRS local matrix without the np.eye/np.diag allocations.

        ``rotation @ diag(scale)`` scales the columns of the rotation matrix, which
        is exactly ``rotation * scale`` broadcast over rows; building the 4x4 by
        hand avoids two temporaries per node per call - this function is called
        fifty times a frame.
        """
        m=np.empty((4,4))
        m[:3,:3]=rotations[i]*scale[i]
        m[:3,3]=translation[i]
        m[3,:3]=0.0;m[3,3]=1.0
        return m

    def _build_children(self):
        children={}
        for node,parent in self.parents.items():
            children.setdefault(parent,[]).append(node)
        return children

    def globals(self,translation,rotations,scale):
        result=[None]*len(self.nodes)
        local=self._local_matrix
        for i in self.order:
            parent=self.parents.get(i)
            m=local(translation,rotations,scale,i)
            result[i]=(result[parent]@m if parent is not None else m)
        return result

    def update_subtree(self,result,translation,rotations,scale,root):
        """Recompute ``root`` and its descendants in place.

        Moving one bone changes only its own subtree, so re-deriving the whole
        skeleton (fingers included) for every leg iteration is wasted work.
        """
        stack=[root]
        local=self._local_matrix
        while stack:
            i=stack.pop()
            parent=self.parents.get(i)
            m=local(translation,rotations,scale,i)
            result[i]=(result[parent]@m if parent is not None else m)
            stack.extend(self.children.get(i,()))

    @staticmethod
    def _sample_track(times,values,kind,time,path):
        if time<=times[0]:return values[0].copy()
        if time>=times[-1]:return values[-1].copy()
        i=bisect_right(times,time)-1
        if kind=='STEP':return values[i].copy()
        w=(time-times[i])/(times[i+1]-times[i])
        return qslerp(values[i],values[i+1],w) if path=='rotation' else values[i]*(1-w)+values[i+1]*w

    def sample(self,name,phase,overlap=.12):
        """Loop a clip via overlapping end/start cross-fade, returning TRS arrays.

        The clip is evaluated fresh each time. Previous IK never accumulates.
        """
        tracks,duration=self._clips[name]
        if not 0<=overlap<.5:raise ValueError('invalid overlap')
        t=(phase%1.0)*duration*(1-overlap);cross=duration*overlap
        translations=self.base_t.copy();scales=self.base_s.copy();quats=self.base_q.copy()
        for node,path,times,values,kind in tracks:
            a=self._sample_track(times,values,kind,t,path)
            if cross>0 and t<cross:
                old=self._sample_track(times,values,kind,t+duration*(1-overlap),path)
                u=t/cross;blend=u*u*u*(u*(6*u-15)+10)
                a=qslerp(old,a,blend) if path=='rotation' else old*(1-blend)+a*blend
            if path=='translation':translations[node]=a
            elif path=='scale':scales[node]=a
            elif path=='rotation':quats[node]=a
        rotations=np.asarray([qmatrix(q) for q in quats])
        return translations,rotations,scales

    def skin_matrices(self,global_matrices):
        return np.asarray([global_matrices[node]@self.inverse_bind[j] for j,node in enumerate(self.joints)])
