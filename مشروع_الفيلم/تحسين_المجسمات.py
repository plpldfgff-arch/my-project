#!/usr/bin/env python3
"""Create smaller rendering copies of the two licensed Rocketbox avatars.

The rig and geometry stay unchanged. Unused wardrobe meshes and actions are
omitted, facial shape keys are narrowed to those used, and textures are resized.
The untouched source GLBs remain alongside the output for future work.
"""
from pathlib import Path
from PIL import Image
import io,json,struct

ROOT=Path(__file__).resolve().parent
keep_shapes=['eyeBlinkLeft','eyeBlinkRight','browInnerUp','browDownLeft','browDownRight',
             'mouthFrownLeft','mouthFrownRight','mouthSmileLeft','mouthSmileRight',
             'eyeSquintLeft','eyeSquintRight','mouthPressLeft','mouthPressRight']
wardrobe={'male':{'Body','Hair','Top_shirt','Skin_shirt','Trousers','Shoes'},
          'female':{'Body','Hair','Outfit_original','Skin_original'}}

def make(source,target,gender):
 b=source.read_bytes();json_size=struct.unpack_from('<I',b,12)[0]
 j=json.loads(b[20:20+json_size]);chunk=20+json_size;length,typ=struct.unpack_from('<II',b,chunk)
 old=memoryview(b)[chunk+8:chunk+8+length]
 nodes=j['nodes'];meshes=j['meshes']
 for node in nodes:
  if 'mesh' in node and node.get('name') not in wardrobe[gender]:
   node.pop('mesh',None);node.pop('skin',None)
  elif 'mesh' in node:
   mesh=meshes[node['mesh']]
   if mesh.get('weights'):
    names=mesh.get('extras',{}).get('targetNames',[])
    use=[i for i,n in enumerate(names) if n in keep_shapes] if node['name'] in {'Body','Hair'} else []
    for p in mesh['primitives']:
     if 'targets' in p:
      if use:p['targets']=[p['targets'][i] for i in use]
      else:p.pop('targets')
    if use:
     mesh['weights']=[mesh['weights'][i] for i in use];mesh['extras']['targetNames']=[names[i] for i in use]
    else:
     mesh.pop('weights',None);mesh.get('extras',{}).pop('targetNames',None)
 # Actions are from the original compatible rig; additional work and sitting
 # actions are stored separately in the baked animation bundle.
 names={'Idle','Walk','Argue','Think','Shrug','Phone','Drink'}
 j['animations']=[a for a in j.get('animations',[]) if a.get('name') in names]
 image_by_view={im['bufferView']:im for im in j['images'] if 'bufferView' in im}
 data=bytearray()
 for i,view in enumerate(j['bufferViews']):
  off=view.get('byteOffset',0);raw=bytes(old[off:off+view['byteLength']])
  if i in image_by_view:
   imeta=image_by_view[i];img=Image.open(io.BytesIO(raw));name=imeta.get('name','').lower()
   cap=512 if ('normal' in name or 'rough' in name) else 1024
   img.thumbnail((cap,cap),Image.Resampling.LANCZOS)
   output=io.BytesIO();img.save(output,'WEBP',quality=94 if 'normal' in name else 90,method=4)
   raw=output.getvalue();imeta['mimeType']='image/webp'
  while len(data)%4:data.append(0)
  view['byteOffset']=len(data);view['byteLength']=len(raw);data.extend(raw)
 while len(data)%4:data.append(0)
 j['buffers'][0]['byteLength']=len(data)
 text=json.dumps(j,separators=(',',':'),ensure_ascii=False).encode()
 while len(text)%4:text+=b' '
 glb=struct.pack('<4sII',b'glTF',2,12+8+len(text)+8+len(data))+struct.pack('<I4s',len(text),b'JSON')+text+struct.pack('<I4s',len(data),b'BIN\x00')+data
 target.write_bytes(glb)
 print(source.name,'->',target.name,'bytes',len(glb))

if __name__=='__main__':
 make(ROOT/'رجل.glb',ROOT/'رجل_خفيف.glb','male')
 make(ROOT/'امرأة.glb',ROOT/'امرأة_خفيفة.glb','female')
