// Deterministic 20-second silent short. Art direction, temporal blocking, props,
// compositing and the checks below are custom. The actress and mocap are reused
// with credit; the locations are 2-D generated plates, not modeled spaces.
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const query=new URLSearchParams(location.search),W=Number(query.get('w')||540),H=Number(query.get('h')||960);
const canvas=document.getElementById('film');
const renderer=new THREE.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(1);renderer.setSize(W,H,false);renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.05;renderer.autoClear=false;
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFShadowMap;
const textureLoader=new THREE.TextureLoader();
const [home,bedroom,park,photo]=await Promise.all(['الخلفية_البيت.png','الخلفية_الغرفة.png','الخلفية_الحديقة.png','صورة_العائلة.png'].map(s=>textureLoader.loadAsync(encodeURI('./'+s))));
for(const x of [home,bedroom,park,photo]){x.colorSpace=THREE.SRGBColorSpace;x.minFilter=THREE.LinearFilter;x.magFilter=THREE.LinearFilter;}
const bgScene=new THREE.Scene(),screenCam=new THREE.OrthographicCamera(-1,1,1,-1,0,2);screenCam.position.z=1;
const bgMat=new THREE.ShaderMaterial({uniforms:{tex:{value:home},zoom:{value:1},shift:{value:0},shiftY:{value:0}},depthWrite:false,depthTest:false,
 vertexShader:'varying vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position,1.);}',
 fragmentShader:'uniform sampler2D tex;uniform float zoom;uniform float shift;uniform float shiftY;varying vec2 vUv;void main(){vec2 uv=(vUv-.5)/zoom+.5+vec2(shift,shiftY);gl_FragColor=vec4(texture2D(tex,uv).rgb,1.);\n#include <colorspace_fragment>\n}'});
bgScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),bgMat));
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(32,W/H,.05,100);camera.position.set(.25,1.82,4.9);const cameraTarget=new THREE.Vector3(0,1.0,0);camera.lookAt(cameraTarget);
const hemi=new THREE.HemisphereLight(0xfff3df,0x6e665a,1.15);scene.add(hemi);
const sun=new THREE.DirectionalLight(0xffe4ba,2.0);sun.position.set(-3.6,5,4.5);sun.castShadow=true;sun.shadow.mapSize.set(1024,1024);sun.shadow.camera.left=-3;sun.shadow.camera.right=3;sun.shadow.camera.top=3;sun.shadow.camera.bottom=-3;sun.shadow.bias=-.0003;sun.shadow.normalBias=.015;scene.add(sun);
const fill=new THREE.DirectionalLight(0xd8e7ff,.50);fill.position.set(3,2,-3);scene.add(fill);
const floor=new THREE.Mesh(new THREE.PlaneGeometry(20,20),new THREE.ShadowMaterial({color:0x2a2920,opacity:.22}));floor.rotation.x=-Math.PI/2;floor.position.y=.001;floor.receiveShadow=true;scene.add(floor);
const shadowCanvas=document.createElement('canvas');shadowCanvas.width=shadowCanvas.height=256;
const sg=shadowCanvas.getContext('2d'),rad=sg.createRadialGradient(128,128,7,128,128,124);rad.addColorStop(0,'rgba(28,28,23,.50)');rad.addColorStop(.45,'rgba(28,28,23,.20)');rad.addColorStop(1,'rgba(28,28,23,0)');sg.fillStyle=rad;sg.fillRect(0,0,256,256);
const shadowTex=new THREE.CanvasTexture(shadowCanvas);shadowTex.colorSpace=THREE.SRGBColorSpace;
const blob=new THREE.Mesh(new THREE.PlaneGeometry(.83,.53),new THREE.MeshBasicMaterial({map:shadowTex,transparent:true,opacity:.70,depthWrite:false}));blob.rotation.x=-Math.PI/2;blob.position.y=.006;scene.add(blob);
const loader=new GLTFLoader(),main=await loader.loadAsync(encodeURI('../مشروع_الفيلم/امرأة_خفيفة.glb'));
const root=new THREE.Group();root.add(main.scene);scene.add(root);
const morph=[],visible=[];
main.scene.traverse(o=>{
 if(!o.isMesh)return;
 if(['Outfit_original','Skin_original'].includes(o.name))o.visible=true;
 o.castShadow=true;o.receiveShadow=true;o.frustumCulled=false;
 if(o.name==='Hair'){o.material.transparent=false;o.material.alphaTest=.45;o.material.side=THREE.DoubleSide;o.material.depthWrite=true;}
 if(o.morphTargetDictionary){const wanted=['eyeBlinkLeft','eyeBlinkRight','browInnerUp','browDownLeft','browDownRight','mouthFrownLeft','mouthFrownRight','mouthSmileLeft','mouthSmileRight','eyeSquintLeft','eyeSquintRight','mouthPressLeft','mouthPressRight'];const keys=(o.name==='Body'||o.name==='Hair')?wanted.filter(k=>k in o.morphTargetDictionary):[];const ix=keys.map(k=>o.morphTargetDictionary[k]);for(const key of Object.keys(o.geometry.morphAttributes))o.geometry.morphAttributes[key]=ix.map(i=>o.geometry.morphAttributes[key][i]);if(keys.length){o.morphTargetDictionary=Object.fromEntries(keys.map((k,i)=>[k,i]));o.morphTargetInfluences=keys.map(()=>0);morph.push(o)}else{o.geometry.morphAttributes={};o.morphTargetDictionary=undefined;o.morphTargetInfluences=undefined}}
 if(o.isSkinnedMesh&&o.visible&&o.geometry.attributes.skinIndex)visible.push(o);
});
const clips=Object.fromEntries(main.animations.map(c=>[c.name,c]));
// The native walk's hips travel 1.4545 m per 1.2 s. Convert to an in-place
// loop, preserve vertical/lateral details, then let the path supply travel.
const hip=clips.Walk.tracks.find(t=>t.name==='mixamorigHips.position');const interp0=hip.createInterpolant(),walkStart=new THREE.Vector3().fromArray(interp0.evaluate(0)),walkEnd=new THREE.Vector3().fromArray(interp0.evaluate(clips.Walk.duration-.00001));const stride=walkEnd.z-walkStart.z;
for(let i=0;i<hip.times.length;i++){const u=Math.min(1,Math.max(0,hip.times[i]/clips.Walk.duration));hip.values[i*3]-=THREE.MathUtils.lerp(walkStart.x,walkEnd.x,u);hip.values[i*3+2]-=THREE.MathUtils.lerp(walkStart.z,walkEnd.z,u);}
// Evaluate original track bases each frame before blending or adding corrections,
// so holding the same capture time never accumulates IK/rotations.
const tracks={};for(const [name,clip] of Object.entries(clips)){tracks[name]=clip.tracks.map(tr=>{const dot=tr.name.lastIndexOf('.'),node=main.scene.getObjectByName(tr.name.slice(0,dot)),property=tr.name.slice(dot+1);return {node,property,interp:tr.createInterpolant()}}).filter(x=>x.node&&x.node[x.property]&&x.node[x.property].fromArray)}
function evalTrack(name,t,filter=()=>true){t=Math.max(0,Math.min(clips[name].duration-.00001,t));for(const r of tracks[name])if(filter(r))r.node[r.property].fromArray(r.interp.evaluate(t));}
const tempQ=new THREE.Quaternion(),tempV=new THREE.Vector3();
function blendTracks(name,t,w){if(w<=0)return;t=Math.max(0,Math.min(clips[name].duration-.00001,t));for(const r of tracks[name]){const o=r.node[r.property],v=r.interp.evaluate(t);if(r.property==='quaternion')o.slerp(tempQ.fromArray(v),w);else o.lerp(tempV.fromArray(v),w);}}
const hand=main.scene.getObjectByName('mixamorigRightHand'),head=main.scene.getObjectByName('mixamorigHead'),upperSpine=main.scene.getObjectByName('mixamorigSpine2');
// Thin 100 x 125 mm photographic print. Its position is in the mocap hand's
// coordinates. The paper is not simulated; the right-hand finger capture keeps
// its edge near the curled fingers throughout the walking/standing clips.
const paperW=.100,paperH=.125,paperThickness=.003;
// Tuned against thumb/index/middle-finger vertices and triangle-box tests.
const grip={x:.126,y:.066,z:.025,angle:-.36};
const held=new THREE.Group();hand.add(held);held.position.set(grip.x,grip.y,grip.z);held.rotation.z=grip.angle;
const paperMat=new THREE.MeshStandardMaterial({color:0xf5ead7,roughness:.86});
const card=new THREE.Mesh(new THREE.BoxGeometry(paperW,paperThickness,paperH),paperMat);held.add(card);card.castShadow=true;
const picMat=new THREE.MeshBasicMaterial({map:photo,side:THREE.DoubleSide});
// Photo appears on each broad face; the cream border remains visible.
for(const side of [-1,1]){const pic=new THREE.Mesh(new THREE.PlaneGeometry(paperW-.008,(paperW-.008)/.8),picMat);pic.rotation.x=side*Math.PI/2;pic.rotation.z=Math.PI;pic.position.y=side*(paperThickness/2+.00015);held.add(pic);}
// Full-screen opening: the identical picture is a separate insert, framed by
// a quiet mount. It isn't a live scene of children and no separation is explained.
const introScene=new THREE.Scene(),introCam=new THREE.OrthographicCamera(-W/H,W/H,1,-1,.01,10);introCam.position.z=3;
const introGroup=new THREE.Group();introScene.add(introGroup);
const introShadow=new THREE.Mesh(new THREE.PlaneGeometry(.960,1.205),new THREE.MeshBasicMaterial({color:0x171411,transparent:true,opacity:.34}));introShadow.position.set(.027,-.035,-.03);introGroup.add(introShadow);
const introMount=new THREE.Mesh(new THREE.PlaneGeometry(.945,1.180),new THREE.MeshBasicMaterial({color:0xede5d5}));introGroup.add(introMount);
const introPhoto=new THREE.Mesh(new THREE.PlaneGeometry(.882,1.1025),new THREE.MeshBasicMaterial({map:photo}));introPhoto.position.z=.01;introGroup.add(introPhoto);
// A soft vignette over the opening room plate draws attention to the memory.
const introShade=new THREE.Mesh(new THREE.PlaneGeometry(2,2),new THREE.MeshBasicMaterial({color:0x191714,transparent:true,opacity:.56,depthTest:false}));introShade.frustumCulled=false;
const introShadeScene=new THREE.Scene();introShadeScene.add(introShade);
const fadeScene=new THREE.Scene(),fadeMat=new THREE.MeshBasicMaterial({color:0x000000,transparent:true,opacity:0,depthTest:false,depthWrite:false});fadeScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),fadeMat));
const clamp=x=>Math.max(0,Math.min(1,x));
function ease(a,b,t){const u=clamp((t-a)/(b-a));return u*u*(3-2*u)}
const lerp=THREE.MathUtils.lerp;
const cycle=(x,d)=>((x%d)+d)%d;
function face(t,quiet){let blink=0;for(const x of [3.4,6.15,8.8,11.4,14.5,17.3,19.1])blink=Math.max(blink,Math.max(0,1-Math.abs(t-x)/.12));for(const o of morph){for(const [n,i] of Object.entries(o.morphTargetDictionary)){let v=0;if(n==='eyeBlinkLeft'||n==='eyeBlinkRight')v=blink;if(n==='browInnerUp')v=.12+.12*quiet;if(n==='mouthFrownLeft'||n==='mouthFrownRight')v=.035+.08*quiet;if(n==='mouthSmileLeft'||n==='mouthSmileRight')v=.04*ease(18.3,19.3,t);o.morphTargetInfluences[i]=v;}}}
function rotateWorld(bone,q){bone.parent.updateWorldMatrix(true,false);const p=bone.parent.getWorldQuaternion(new THREE.Quaternion());bone.quaternion.premultiply(p.clone().invert().multiply(q).multiply(p));bone.updateWorldMatrix(true,true)}
// Saved foot-mesh vertices for quick ground correction. This is a simple
// vertical correction, not a physics solver or full foot-locking algorithm.
const outfit=main.scene.getObjectByName('Outfit_original');let shoeIds=[];if(outfit?.geometry.attributes.skinIndex){const a=outfit.geometry.attributes.skinIndex,b=outfit.geometry.attributes.skinWeight;for(let i=0;i<a.count;i++){let s=0;for(let j=0;j<4;j++){let n=outfit.skeleton.bones[a.getComponent(i,j)]?.name||'';if(/(LeftFoot|RightFoot|LeftToe|RightToe)/.test(n))s+=b.getComponent(i,j)}if(s>.25)shoeIds.push(i)}}
function ground(){root.position.y=0;scene.updateMatrixWorld(true);outfit.skeleton.update();let low=Infinity,v=new THREE.Vector3();for(const i of shoeIds){outfit.getVertexPosition(i,v).applyMatrix4(outfit.matrixWorld);low=Math.min(low,v.y)}root.position.y=THREE.MathUtils.clamp(.002-low,-.065,.065);scene.updateMatrixWorld(true);return low;}
const fadePeak=(at,t)=>{let d=Math.abs(t-at);return d<.16?1-ease(0,.16,d):0};
function shotInfo(t){if(t<2.15)return {name:'memory',s:t,start:0};if(t<7.05)return {name:'home',s:t-2.15,start:2.15};if(t<12.50)return {name:'bedroom',s:t-7.05,start:7.05};return {name:'park',s:t-12.50,start:12.50};}
let state={};
function setFrame(t,render=true){
 t=THREE.MathUtils.clamp(t,0,19.9999);const sh=shotInfo(t);let photoIntro=sh.name==='memory';
 bgMat.uniforms.tex.value=sh.name==='bedroom'?bedroom:sh.name==='park'?park:home;
 root.visible=!photoIntro;blob.visible=!photoIntro;floor.visible=!photoIntro;
 if(!photoIntro){
  // Every location uses a continuous path and a small deliberate stop; the
  // walk phase follows the travelled distance rather than unrelated clock time.
  const cfg=sh.name==='home'?{x0:-.81,z0:-.42,d:1.34,walk:2.42,rest:2.05,yaw:1.22,phase:0}:
            sh.name==='bedroom'?{x0:-.80,z0:-.39,d:1.05,walk:2.25,rest:1.95,yaw:1.02,phase:.24}:
            {x0:-.84,z0:-.38,d:1.28,walk:2.50,rest:2.10,yaw:1.32,phase:.36};
  const move=ease(0,cfg.walk,sh.s),dist=cfg.d*move;
  // The root and feet keep their heading during the final glance: the chest
  // and head turn instead, avoiding a planted whole-body pivot/foot slide.
  const walkYaw=cfg.yaw;root.rotation.y=walkYaw;root.position.set(cfg.x0+Math.sin(walkYaw)*dist,0,cfg.z0+Math.cos(walkYaw)*dist);
  const phase=cycle(cfg.phase+dist/stride*clips.Walk.duration,clips.Walk.duration);
  evalTrack('Walk',phase);
  const rest=ease(cfg.rest,cfg.walk+.42,sh.s);blendTracks('Idle',1.4+Math.max(0,sh.s-cfg.rest),rest);
  // The restrained right arm comes from a captured grip, not the idle/walk
  // arm swing. Only the shoulder, upper arm, forearm, wrist, and fingers are
  // replaced; the other limbs remain driven by the walk and idle captures.
  const raise=(sh.name==='home'?ease(2.5,3.8,sh.s)*(1-.25*ease(4.35,4.9,sh.s)):sh.name==='bedroom'?.20*ease(2.5,3.8,sh.s):.52*ease(3.0,4.7,sh.s));
  evalTrack('Drink',.8+raise*1.05,r=>/^mixamorigRight(Shoulder|Arm|ForeArm|Hand)/.test(r.node.name));
  face(t,rest);
  scene.updateMatrixWorld(true);
  const glance=sh.name==='park'?ease(3.7,5.6,sh.s):0;
  if(glance>0){rotateWorld(upperSpine,new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,1,0),-.52*glance));rotateWorld(head,new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,1,0),-.35*glance));}
  const look=sh.name==='bedroom'?.035+.10*ease(2.4,3.3,sh.s):.06+.23*ease(2.6,3.7,sh.s);
  rotateWorld(head,new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1,0,0),look));
  const rawLow=ground();blob.position.x=root.position.x;blob.position.z=root.position.z;blob.material.opacity=sh.name==='park'?.60:.74;
  const close=sh.name==='home'?.36*ease(2.65,4.7,sh.s):sh.name==='bedroom'?.16*ease(2.4,4.7,sh.s):ease(3.55,6.9,sh.s);
  camera.fov=32-(sh.name==='park'?16:9)*close;camera.updateProjectionMatrix();camera.position.set(.25,1.82,4.9);
  const follow=.18+.72*ease(1.6,3.25,sh.s);cameraTarget.set(root.position.x*follow,1.0+.27*close,0);camera.lookAt(cameraTarget);
  bgMat.uniforms.zoom.value=Math.tan(THREE.MathUtils.degToRad(16))/Math.tan(THREE.MathUtils.degToRad(camera.fov/2));bgMat.uniforms.shift.value=.05*close;bgMat.uniforms.shiftY.value=.055*close;
  sun.intensity=sh.name==='park'?2.25:1.9;hemi.intensity=sh.name==='bedroom'?1.05:1.15;
  state={t,shot:sh.name,s:sh.s,dist,phase,rest,raise,root:root.position.toArray(),fov:camera.fov,rawLow};
 }else{
  bgMat.uniforms.zoom.value=1.18;bgMat.uniforms.shift.value=0;bgMat.uniforms.shiftY.value=0;
  introGroup.scale.setScalar(.96+.05*ease(0,2.15,t));introGroup.rotation.z=lerp(-.014,.004,ease(0,2.15,t));
  state={t,shot:'memory'};
 }
 fadeMat.opacity=Math.max(1-ease(0,.42,t),fadePeak(2.15,t),fadePeak(7.05,t),fadePeak(12.5,t),ease(19.55,20,t));
 if(render){renderer.clear();renderer.render(bgScene,screenCam);renderer.clearDepth();if(photoIntro){renderer.render(introShadeScene,screenCam);renderer.clearDepth();renderer.render(introScene,introCam)}else renderer.render(scene,camera);if(fadeMat.opacity>.0001){renderer.clearDepth();renderer.render(fadeScene,screenCam)}}
 return state;
}
// All visible skinned vertices are checked against a finite card box; hand
// vertices and the nearest triangle samples are separately reported. This is a
// finite sampling strategy, not a continuous-triangle collision proof.
const checkMeshes=visible.map(o=>{const ii=o.geometry.attributes.skinIndex,ww=o.geometry.attributes.skinWeight;const handIds=[];for(let i=0;i<ii.count;i++){let s=0;for(let j=0;j<4;j++){const n=o.skeleton.bones[ii.getComponent(i,j)]?.name||'';if(n.startsWith('mixamorigRightHand'))s+=ww.getComponent(i,j)}if(s>.5)handIds.push(i)}return{o,handIds:new Set(handIds)}});
const testThickness=paperThickness+.0003; // includes the photograph's two slightly offset faces
const cardBounds=new THREE.Box3(new THREE.Vector3(-paperW/2,-testThickness/2,-paperH/2),new THREE.Vector3(paperW/2,testThickness/2,paperH/2));
const tri=new THREE.Triangle();
function boxSigned(p){const dx=Math.abs(p.x)-paperW/2,dy=Math.abs(p.y)-testThickness/2,dz=Math.abs(p.z)-paperH/2;return Math.hypot(Math.max(dx,0),Math.max(dy,0),Math.max(dz,0))+Math.min(Math.max(dx,dy,dz),0)}
window.stats=t=>{const st=setFrame(t,false);if(st.shot==='memory')return st;held.updateWorldMatrix(true,true);const inv=held.matrixWorld.clone().invert();let min=Infinity,minHand=Infinity,inside=0,insideHand=0,minGround=Infinity,close=null;const p=new THREE.Vector3();
 for(const {o,handIds} of checkMeshes){o.skeleton.update();for(let i=0;i<o.geometry.attributes.position.count;i++){o.getVertexPosition(i,p).applyMatrix4(o.matrixWorld);minGround=Math.min(minGround,p.y);p.applyMatrix4(inv);const d=boxSigned(p);if(d<min){min=d;close={mesh:o.name,index:i,p:p.toArray()}}if(d<0)inside++;if(handIds.has(i)){minHand=Math.min(minHand,d);if(d<0)insideHand++}}}
 return {...st,inside,insideHand,min,minHand,minGround,close,heldWorld:held.getWorldPosition(new THREE.Vector3()).toArray(),feet:['mixamorigLeftFoot','mixamorigRightFoot'].map(n=>main.scene.getObjectByName(n).getWorldPosition(new THREE.Vector3()).toArray())};};
window.triangleStats=t=>{const st=setFrame(t,false);if(st.shot==='memory')return st;held.updateWorldMatrix(true,true);const inv=held.matrixWorld.clone().invert();let min=Infinity,hits=0,triangleBoxHits=0,candidates=0,worst=null,firstBoxHit=null,p=new THREE.Vector3();
 for(const {o} of checkMeshes){o.skeleton.update();const count=o.geometry.attributes.position.count,values=new Float64Array(count*3);for(let i=0;i<count;i++){o.getVertexPosition(i,p).applyMatrix4(o.matrixWorld).applyMatrix4(inv);values[i*3]=p.x;values[i*3+1]=p.y;values[i*3+2]=p.z;}
  const index=o.geometry.index,n=index?index.count:count;for(let j=0;j<n;j+=3){let a=(index?index.getX(j):j)*3,b=(index?index.getX(j+1):j+1)*3,c=(index?index.getX(j+2):j+2)*3;
   let ax=values[a],ay=values[a+1],az=values[a+2],bx=values[b],by=values[b+1],bz=values[b+2],cx=values[c],cy=values[c+1],cz=values[c+2];
   if(Math.min(ax,bx,cx)>paperW/2+.004||Math.max(ax,bx,cx)<-paperW/2-.004||Math.min(ay,by,cy)>testThickness/2+.004||Math.max(ay,by,cy)<-testThickness/2-.004||Math.min(az,bz,cz)>paperH/2+.004||Math.max(az,bz,cz)<-paperH/2-.004)continue;
   candidates++;tri.a.set(ax,ay,az);tri.b.set(bx,by,bz);tri.c.set(cx,cy,cz);if(cardBounds.intersectsTriangle(tri)){triangleBoxHits++;if(!firstBoxHit)firstBoxHit={mesh:o.name,triangle:j/3};}
   for(const [u,v] of [[.25,0],[.5,0],[.75,0],[0,.25],[0,.5],[0,.75],[.25,.75],[.5,.5],[.75,.25],[1/3,1/3],[.2,.4],[.4,.2],[.4,.4]]){let k=1-u-v;p.set(k*ax+u*bx+v*cx,k*ay+u*by+v*cy,k*az+u*bz+v*cz);const d=boxSigned(p);if(d<min){min=d;worst={mesh:o.name,triangle:j/3,p:p.toArray()}}if(d<0)hits++;}
  }}return {t,shot:st.shot,min,hits,triangleBoxHits,candidates,worst,firstBoxHit};};
window.frame=setFrame;window.meta=()=>({duration:20,stride,clipDurations:Object.fromEntries(Object.entries(clips).map(([n,c])=>[n,c.duration])),shoeVertices:shoeIds.length,card:{width:paperW,height:paperH,thickness:paperThickness,grip}});
window.ready=true;window.frame(0);

// Development probe: search a planar photo pose in hand-local coordinates.
window.searchGrip=()=>{
 setFrame(3,false);hand.updateWorldMatrix(true,true);const inv=hand.matrixWorld.clone().invert(),cloud=[],meshes=[];let v=new THREE.Vector3(),counts={Thumb:0,Index:0,Middle:0};
 for(const {o} of checkMeshes){o.skeleton.update();let n=o.geometry.attributes.position.count,pts=new Float64Array(n*3),ii=o.geometry.attributes.skinIndex,ww=o.geometry.attributes.skinWeight;for(let i=0;i<n;i++){o.getVertexPosition(i,v).applyMatrix4(o.matrixWorld).applyMatrix4(inv);pts[i*3]=v.x;pts[i*3+1]=v.y;pts[i*3+2]=v.z;let wt={Thumb:0,Index:0,Middle:0};for(let j=0;j<4;j++){let name=o.skeleton.bones[ii.getComponent(i,j)]?.name||'';for(const k of Object.keys(wt))if(name.startsWith('mixamorigRightHand'+k))wt[k]+=ww.getComponent(i,j)}for(const k of Object.keys(wt))if(wt[k]>.45){cloud.push([v.x,v.y,v.z,k]);counts[k]++}}
 let arr=o.geometry.index,ids=[];if(arr)for(let i=0;i<arr.count;i++)ids.push(arr.getX(i));else for(let i=0;i<n;i++)ids.push(i);meshes.push({pts,ids,name:o.name})}
 let ret=[];const hh=paperH/2,hw=paperW/2,ht=testThickness/2;
 for(let a=-.9;a<=.901;a+=.18){let co=Math.cos(a),si=Math.sin(a);for(let x=.12;x<=.221;x+=.003)for(let y=.015;y<=.111;y+=.003){const z=.025;let near={Thumb:1,Index:1,Middle:1},vertexIn=false;
  for(const [xx,yy,zz,k] of cloud){let dx=xx-x,dy=yy-y,px=co*dx+si*dy,py=-si*dx+co*dy,pz=zz-z;let bx=Math.abs(px)-hw,by=Math.abs(py)-ht,bz=Math.abs(pz)-hh;let d=Math.hypot(Math.max(bx,0),Math.max(by,0),Math.max(bz,0))+Math.min(Math.max(bx,by,bz),0);near[k]=Math.min(near[k],d);if(d<0){vertexIn=true;break}}
  if(vertexIn||near.Thumb>.008||near.Index>.008)continue;
  let collision=false;
  for(const m of meshes){let p=m.pts,id=m.ids;for(let j=0;j<id.length;j+=3){let val=[];for(let q=0;q<3;q++){let n=id[j+q]*3,dx=p[n]-x,dy=p[n+1]-y;val.push([co*dx+si*dy,-si*dx+co*dy,p[n+2]-z])}let [A,B,C]=val;if(Math.min(A[0],B[0],C[0])>hw||Math.max(A[0],B[0],C[0])<-hw||Math.min(A[1],B[1],C[1])>ht||Math.max(A[1],B[1],C[1])<-ht||Math.min(A[2],B[2],C[2])>hh||Math.max(A[2],B[2],C[2])<-hh)continue;tri.a.fromArray(A);tri.b.fromArray(B);tri.c.fromArray(C);if(cardBounds.intersectsTriangle(tri)){collision=true;break}}if(collision)break}
  if(!collision){ret.push({x:+x.toFixed(4),y:+y.toFixed(4),z,a:+a.toFixed(4),near,score:near.Thumb+near.Index+.3*near.Middle})}
 }}
 ret.sort((a,b)=>a.score-b.score);return {counts,tested:'approx 12,000',found:ret.length,best:ret.slice(0,35)};
};
window.configureGrip=({x,y,z,a})=>{held.position.set(x,y,z);held.rotation.z=a;};
