"""Bake selected Microsoft Rocketbox FBX motions onto the matching avatar skeleton.

Build-time tool only (Blender 4.2, Rocketbox MIT FBX animation inputs). The film
uses already-baked animation files; no retargeting is done at playback time.
Usage: blender -b -t 2 --python تحويل_الحركات.py -- male|female
"""
import bpy
import os, sys, math, json
from pathlib import Path
from mathutils import Matrix, Quaternion, Vector

project = Path(__file__).resolve().parent
temp = project.parent / 'film_temp' / 'motions'
gender = sys.argv[sys.argv.index('--')+1]
assert gender in ('male', 'female')
model = project / ('رجل.glb' if gender == 'male' else 'امرأة.glb')
output = project / ('حركات_الرجل.glb' if gender == 'male' else 'حركات_المرأة.glb')
clips = ([('Work', 'm_work_table', None), ('SitIdle','m_sit_table_idle_neutral_01', 361),
          ('Yawn','m_sit_table_idle_yawn',None), ('Weary','m_sit_table_gestic_thoughtful',None),
          ('SitDown','m_sit_down_chair_01',None)] if gender == 'male' else
         [('Papers','f_documents_check',None), ('Work','f_work_table',None), ('Listen','f_gestic_listen_sad_01',None)])

bones = {'Bip01 Pelvis':'Hips','Bip01 Spine':'Spine','Bip01 Spine1':'Spine1','Bip01 Spine2':'Spine2',
         'Bip01 Neck':'Neck','Bip01 Head':'Head','Bip01 LEye':'LeftEye','Bip01 REye':'RightEye'}
for letter,side in [('L','Left'),('R','Right')]:
 for src,dst in [('Clavicle','Shoulder'),('UpperArm','Arm'),('Forearm','ForeArm'),('Hand','Hand'),
                 ('Thigh','UpLeg'),('Calf','Leg'),('Foot','Foot'),('Toe0','ToeBase')]:
  bones[f'Bip01 {letter} {src}'] = side+dst
 for i,finger in enumerate(['Thumb','Index','Middle','Ring','Pinky']):
  bones[f'Bip01 {letter} Finger{i}']=side+'Hand'+finger+'1'
  bones[f'Bip01 {letter} Finger{i}1']=side+'Hand'+finger+'2'
  bones[f'Bip01 {letter} Finger{i}2']=side+'Hand'+finger+'3'
back={v:k for k,v in bones.items()}

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(model))
rig=next(o for o in bpy.data.objects if o.type=='ARMATURE')
# Existing tracks stay in the full avatar file, not in this extra animation bundle.
rig.animation_data_clear()
for act in list(bpy.data.actions):bpy.data.actions.remove(act)
rig.animation_data_create()
scene=bpy.context.scene
scene.render.fps=30
ordered=sorted(rig.data.bones,key=lambda b:len(b.parent_recursive))
rest={b.name:b.matrix_local.copy() for b in ordered}
hips='mixamorig:Hips'
for pb in rig.pose.bones:pb.rotation_mode='QUATERNION'

for title,filename,limit in clips:
 scene.frame_set(1)
 before=set(bpy.data.objects)
 bpy.ops.import_scene.fbx(filepath=str(temp/(filename+'.fbx')),automatic_bone_orientation=False)
 new=[o for o in bpy.data.objects if o not in before]
 src=next(o for o in new if o.type=='ARMATURE')
 source_action=src.animation_data.action
 start,end=(int(round(v)) for v in source_action.frame_range)
 if limit is not None:end=min(end,start+limit-1)
 sw=src.matrix_world.copy()
 mapping={}
 for b in ordered:
  short=b.name.removeprefix('mixamorig:')
  srcname=back.get(short,b.name)
  if srcname in src.data.bones:mapping[b.name]=srcname
 srcrest={sn:(sw@src.data.bones[sn].matrix_local) for sn in mapping.values()}
 full=rest[hips].to_quaternion()@srcrest[mapping[hips]].to_quaternion().inverted()
 facing=Quaternion((full.w,0.0,0.0,full.z)).normalized()
 # Rocketbox static sitting clips use a lower armature-origin height. Preserve that
 # relative to the known standing pelvis height rather than force upright posture.
 src_standard_hip=Vector((0.,0.,rest[hips].translation.z))
 action=bpy.data.actions.new(title)
 rig.animation_data.action=action
 indices=list(range(start,end+1,2))
 if indices[-1]!=end:indices.append(end)
 for n,f in enumerate(indices):
  scene.frame_set(f)
  ev=src.evaluated_get(bpy.context.evaluated_depsgraph_get())
  pose={}
  for bone in ordered:
   rel=(rest[bone.parent.name].inverted()@rest[bone.name]) if bone.parent else rest[bone.name]
   parentpose=pose[bone.parent.name] if bone.parent else Matrix.Identity(4)
   base=parentpose@rel
   sn=mapping.get(bone.name)
   if sn:
    srcworld=ev.matrix_world@ev.pose.bones[sn].matrix
    rot=facing@srcworld.to_quaternion()
    loc=base.translation
    if bone.name==hips:loc=rest[hips].translation+facing@(srcworld.translation-src_standard_hip)
    pose[bone.name]=Matrix.Translation(loc)@rot.to_matrix().to_4x4()
   else:pose[bone.name]=base
   basis=rel.inverted()@parentpose.inverted()@pose[bone.name]
   pb=rig.pose.bones[bone.name]
   pb.rotation_quaternion=basis.to_quaternion()
   pb.keyframe_insert(data_path='rotation_quaternion',frame=f-start+1,group=bone.name)
   if bone.name==hips:
    pb.location=basis.translation
    pb.keyframe_insert(data_path='location',frame=f-start+1,group=bone.name)
  if n%100==0:print(title,n,'/',len(indices),flush=True)
 # NLA strips make it possible to export several independently named clips.
 track=rig.animation_data.nla_tracks.new();track.name=title;track.strips.new(title,1,action)
 rig.animation_data.action=None
 for o in new:bpy.data.objects.remove(o,do_unlink=True)
 # Remove source action: it must never be accidentally exported.
 if source_action.users==0:bpy.data.actions.remove(source_action)
 print('BAKED',title, 'samples',len(indices),'seconds',(end-start)/30,'mapped bones',len(mapping),flush=True)

bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig
bpy.ops.export_scene.gltf(filepath=str(output),export_format='GLB',use_selection=True,
                         export_animations=True,export_animation_mode='NLA_TRACKS',
                         export_frame_step=1,export_morph=False,export_yup=True)
print('SAVED',output,output.stat().st_size,flush=True)
