import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const query=new URLSearchParams(location.search), W=Number(query.get('w')||540),H=Number(query.get('h')||960);
const canvas=document.getElementById('film');
const renderer=new THREE.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(W,H,false);renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.05;renderer.autoClear=false;renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFShadowMap;
const bgScene=new THREE.Scene(),bgCamera=new THREE.OrthographicCamera(-1,1,1,-1,0,2);bgCamera.position.z=1;
const bg=await new THREE.TextureLoader().loadAsync(encodeURI('./خلفية_الحديقة.png'));bg.colorSpace=THREE.SRGBColorSpace;
const bgMat=new THREE.ShaderMaterial({uniforms:{tex:{value:bg},zoom:{value:1},shift:{value:0},shiftY:{value:0}},depthWrite:false,depthTest:false,vertexShader:'varying vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position,1.);}',fragmentShader:'uniform sampler2D tex;uniform float zoom;uniform float shift;uniform float shiftY;varying vec2 vUv;void main(){gl_FragColor=vec4(texture2D(tex,(vUv-.5)/zoom+.5+vec2(shift,shiftY)).rgb,1.);\n#include <colorspace_fragment>\n}'});
bgScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),bgMat));
const scene=new THREE.Scene();const camera=new THREE.PerspectiveCamera(31,W/H,.05,100);camera.position.set(.45,1.90,4.6);const target=new THREE.Vector3(0,1.03,0);camera.lookAt(target);
const hemi=new THREE.HemisphereLight(0xfff3de,0x6c6f57,1.1);scene.add(hemi);const sun=new THREE.DirectionalLight(0xffe3b5,2.2);sun.position.set(-3,5,4);sun.castShadow=true;sun.shadow.mapSize.set(1024,1024);sun.shadow.camera.left=-3;sun.shadow.camera.right=3;sun.shadow.camera.top=3;sun.shadow.camera.bottom=-3;sun.shadow.bias=-.0003;sun.shadow.normalBias=.015;scene.add(sun);
const fill=new THREE.DirectionalLight(0xd6eaff,.6);fill.position.set(2.5,2,-3);scene.add(fill);const floor=new THREE.Mesh(new THREE.PlaneGeometry(20,20),new THREE.ShadowMaterial({color:0x292b1b,opacity:.25}));floor.rotation.x=-Math.PI/2;floor.position.y=.002;floor.receiveShadow=true;scene.add(floor);
const loader=new GLTFLoader();const main=await loader.loadAsync(encodeURI('../مشروع_الفيلم/امرأة_خفيفة.glb'));
const root=new THREE.Group();scene.add(root);root.add(main.scene);root.position.set(.16,0,0);root.rotation.y=-.12;
const morph=[];main.scene.traverse(o=>{if(!o.isMesh)return;if(['Outfit_original','Skin_original'].includes(o.name))o.visible=true;o.castShadow=true;o.receiveShadow=true;o.frustumCulled=false;
 if(o.name==='Hair'){o.material.transparent=false;o.material.alphaTest=.45;o.material.side=THREE.DoubleSide;o.material.depthWrite=true}
 if(o.morphTargetDictionary){const wanted=['eyeBlinkLeft','eyeBlinkRight','browInnerUp','browDownLeft','browDownRight','mouthFrownLeft','mouthFrownRight','mouthSmileLeft','mouthSmileRight','eyeSquintLeft','eyeSquintRight','mouthPressLeft','mouthPressRight'];const keys=(o.name==='Body'||o.name==='Hair')?wanted.filter(k=>k in o.morphTargetDictionary):[];const ix=keys.map(k=>o.morphTargetDictionary[k]);for(const k of Object.keys(o.geometry.morphAttributes))o.geometry.morphAttributes[k]=ix.map(i=>o.geometry.morphAttributes[k][i]);if(keys.length){o.morphTargetDictionary=Object.fromEntries(keys.map((k,i)=>[k,i]));o.morphTargetInfluences=keys.map(()=>0);morph.push(o)}else{o.geometry.morphAttributes={};o.morphTargetDictionary=undefined;o.morphTargetInfluences=undefined}}
});
const mixer=new THREE.AnimationMixer(main.scene),clips=Object.fromEntries(main.animations.map(c=>[c.name,c])),actions={};for(const [n,c] of Object.entries(clips)){const a=mixer.clipAction(c);a.play();a.paused=true;a.enabled=false;actions[n]=a}
// Evaluate all animation tracks directly so procedural corrections never accumulate
// when the mocap time is held at the same value for several frames.
const tracks={};for(const [name,clip] of Object.entries(clips)){tracks[name]=clip.tracks.map(tr=>{const dot=tr.name.lastIndexOf('.'),node=main.scene.getObjectByName(tr.name.slice(0,dot)),property=tr.name.slice(dot+1);return {node,property,interp:tr.createInterpolant()}}).filter(x=>x.node&&x.node[x.property]&&x.node[x.property].fromArray)}
function pose(name,t){let tm=Math.max(0,Math.min(clips[name].duration-.0001,t));for(const {node,property,interp} of tracks[name])node[property].fromArray(interp.evaluate(tm));scene.updateMatrixWorld(true)}
const fadeScene=new THREE.Scene(),fadeMat=new THREE.MeshBasicMaterial({color:0x000000,transparent:true,opacity:0,depthTest:false,depthWrite:false});fadeScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),fadeMat));
function draw(){renderer.clear();renderer.render(bgScene,bgCamera);renderer.clearDepth();renderer.render(scene,camera);if(fadeMat.opacity>0){renderer.clearDepth();renderer.render(fadeScene,bgCamera)}}
function v3(o){return o.getWorldPosition(new THREE.Vector3()).toArray().map(x=>+x.toFixed(4))}
const names=['mixamorigHips','mixamorigHead','mixamorigRightShoulder','mixamorigRightArm','mixamorigRightForeArm','mixamorigRightHand','mixamorigRightHandThumb1','mixamorigRightHandThumb2','mixamorigRightHandThumb3','mixamorigRightHandIndex1','mixamorigRightHandIndex2','mixamorigRightHandIndex3','mixamorigRightHandMiddle1','mixamorigRightHandPinky1','mixamorigLeftHand'];
window.bones=(t)=>{pose('Drink',t);const h=main.scene.getObjectByName('mixamorigRightHand');const inv=h.matrixWorld.clone().invert();return Object.fromEntries(names.map(n=>{const b=main.scene.getObjectByName(n);return [n,b?{world:v3(b),handlocal:b.getWorldPosition(new THREE.Vector3()).applyMatrix4(inv).toArray().map(x=>+x.toFixed(4))}:null]}))};
window.handVertices=(t)=>{pose('Drink',t);const h=main.scene.getObjectByName('mixamorigRightHand'),inv=h.matrixWorld.clone().invert(),ret=[];main.scene.traverse(o=>{if(!o.isSkinnedMesh||!o.visible||!o.geometry.attributes.skinIndex)return;o.skeleton.update();let ii=o.geometry.attributes.skinIndex,ww=o.geometry.attributes.skinWeight,v=new THREE.Vector3();for(let i=0;i<ii.count;i++){let sum=0;for(let j=0;j<4;j++){let idx=ii.getComponent(i,j),w=ww.getComponent(i,j),n=o.skeleton.bones[idx]?.name||'';if(n.startsWith('mixamorigRightHand'))sum+=w}if(sum>.5){o.getVertexPosition(i,v).applyMatrix4(o.matrixWorld).applyMatrix4(inv);ret.push([o.name,+v.x.toFixed(4),+v.y.toFixed(4),+v.z.toFixed(4)])}}});return ret};
// A soft contact shadow, separate from the directional-light shadow, grounds the
// 3D actor and waste bin against the generated photographic plate.
const shadowCanvas=document.createElement('canvas');shadowCanvas.width=256;shadowCanvas.height=256;const sh=shadowCanvas.getContext('2d');let grd=sh.createRadialGradient(128,128,8,128,128,125);grd.addColorStop(0,'rgba(24,29,20,.47)');grd.addColorStop(.43,'rgba(24,29,20,.20)');grd.addColorStop(1,'rgba(24,29,20,0)');sh.fillStyle=grd;sh.fillRect(0,0,256,256);const shadowTexture=new THREE.CanvasTexture(shadowCanvas);shadowTexture.colorSpace=THREE.SRGBColorSpace;
function blob(x,z,w,d,opacity){const m=new THREE.MeshBasicMaterial({map:shadowTexture,transparent:true,opacity,depthWrite:false});const p=new THREE.Mesh(new THREE.PlaneGeometry(w,d),m);p.rotation.x=-Math.PI/2;p.position.set(x,.007,z);p.renderOrder=1;scene.add(p)}
blob(.17,.05,.91,.58,.82);
const binPos=new THREE.Vector3(-.43,0,.18);blob(binPos.x,binPos.z,.86,.67,.85);
// A small real open-top litter bin: the back and floor are actual 3D surfaces.
const bin=new THREE.Group();scene.add(bin);bin.position.copy(binPos);
const green=new THREE.MeshStandardMaterial({color:0x1a5d47,roughness:.65,metalness:.12,side:THREE.DoubleSide});
const greenDark=new THREE.MeshStandardMaterial({color:0x123e30,roughness:.84,side:THREE.DoubleSide});
const topY=.79,outerR=.215,innerR=.198;
const wall=new THREE.Mesh(new THREE.CylinderGeometry(outerR,.17,topY,48,1,true),green);wall.position.y=topY/2;wall.castShadow=true;wall.receiveShadow=true;bin.add(wall);
const base=new THREE.Mesh(new THREE.CylinderGeometry(.171,.171,.018,48),greenDark);base.position.y=.015;bin.add(base);
const edgeMat=new THREE.MeshStandardMaterial({color:0x3a8062,roughness:.53,metalness:.16});
const rim=new THREE.Mesh(new THREE.TorusGeometry(.207,.010,10,60),edgeMat);rim.rotation.x=Math.PI/2;rim.position.y=topY;rim.castShadow=true;bin.add(rim);
// A white recycling pictogram is a symbol, not a caption or written words.
const sign=document.createElement('canvas');sign.width=256;sign.height=256;const g=sign.getContext('2d');g.clearRect(0,0,256,256);g.strokeStyle='rgba(237,249,227,.93)';g.fillStyle='rgba(237,249,227,.93)';g.lineWidth=15;g.lineCap='square';
for(let i=0;i<3;i++){const start=-Math.PI/2+i*2*Math.PI/3-.55,end=start+1.45;g.beginPath();g.arc(128,128,58,start,end);g.stroke();let x=128+58*Math.cos(end),y=128+58*Math.sin(end),a=end+Math.PI/2;g.beginPath();g.moveTo(x+Math.cos(a)*19,y+Math.sin(a)*19);g.lineTo(x+Math.cos(a+2.45)*17,y+Math.sin(a+2.45)*17);g.lineTo(x+Math.cos(a-2.45)*17,y+Math.sin(a-2.45)*17);g.closePath();g.fill()}
const signTex=new THREE.CanvasTexture(sign);signTex.colorSpace=THREE.SRGBColorSpace;const signMesh=new THREE.Mesh(new THREE.PlaneGeometry(.22,.22),new THREE.MeshBasicMaterial({map:signTex,transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1}));signMesh.position.set(0,.43,.202);signMesh.rotation.y=.03;bin.add(signMesh);
// A 3D water bottle is oriented across the mocap hand's palm. Its 27 mm radius
// was chosen against actual skinned fingertip vertices, not by camera angle alone.
const hand=main.scene.getObjectByName('mixamorigRightHand');const upper=main.scene.getObjectByName('mixamorigRightArm');const fore=main.scene.getObjectByName('mixamorigRightForeArm');const head=main.scene.getObjectByName('mixamorigHead');
const bottle=new THREE.Group();hand.add(bottle);bottle.position.set(.105,.045,-.030);bottle.rotation.x=Math.PI/2;
const blue=new THREE.MeshStandardMaterial({color:0x91d2dc,roughness:.22,metalness:.06});const lightBlue=new THREE.MeshStandardMaterial({color:0xe0f5ef,roughness:.32,metalness:.03});
const profile=[[-.104,.022],[-.099,.026],[-.078,.027],[-.071,.0265],[-.064,.027],[-.036,.027],[-.031,.0265],[-.026,.027],[.045,.027],[.058,.025],[.069,.018],[.077,.010],[.096,.010],[.098,.0105]].map(([y,r])=>new THREE.Vector2(r,y));
const body=new THREE.Mesh(new THREE.LatheGeometry(profile,32),blue);body.castShadow=true;body.receiveShadow=true;bottle.add(body);
// A closed bottom prevents seeing the arm through the hollow lathe shell.
const bottom=new THREE.Mesh(new THREE.CircleGeometry(.022,32),blue);bottom.rotation.x=Math.PI/2;bottom.position.y=-.104;bottle.add(bottom);
const label=new THREE.Mesh(new THREE.CylinderGeometry(.0272,.0272,.033,32,1,true),lightBlue);label.position.y=.005;label.castShadow=true;bottle.add(label);
const neckRing=new THREE.Mesh(new THREE.TorusGeometry(.010,.0017,6,20),lightBlue);neckRing.rotation.x=Math.PI/2;neckRing.position.y=.098;bottle.add(neckRing);
// Mouth is visible as a dark, small opening; the bottle is not capped while drinking.
const mouth=new THREE.Mesh(new THREE.CircleGeometry(.0075,20),new THREE.MeshBasicMaterial({color:0x215765,side:THREE.DoubleSide}));mouth.rotation.x=-Math.PI/2;mouth.position.y=.0985;bottle.add(mouth);
const dropped=bottle.clone();scene.add(dropped);dropped.visible=false;
const ease=(a,b,t)=>{let u=THREE.MathUtils.clamp((t-a)/(b-a),0,1);return u*u*u*(u*(u*6-15)+10)};
const blend=(a,b,x)=>a+(b-a)*x;
const bonePoint=(o)=>o.getWorldPosition(new THREE.Vector3());
function rotateWorld(bone,q){bone.parent.updateWorldMatrix(true,false);const pq=bone.parent.getWorldQuaternion(new THREE.Quaternion());bone.quaternion.premultiply(pq.clone().invert().multiply(q).multiply(pq));bone.updateWorldMatrix(true,true)}
function ikPoint(effector,target,iterations=12){
 for(let i=0;i<iterations;i++)for(const bone of [fore,upper]){bone.updateWorldMatrix(true,true);let p=bonePoint(bone),e=bonePoint(effector).sub(p),d=target.clone().sub(p);if(e.length()<.00001||d.length()<.00001)continue;e.normalize();d.normalize();let q=new THREE.Quaternion().setFromUnitVectors(e,d);rotateWorld(bone,q)}
}
function setFace(t){let blink=0;for(let x of [0.8,3.6,7.9])blink=Math.max(blink,Math.max(0,1-Math.abs(t-x)/.115));let pleasure=.16*ease(7.0,8.3,t);for(const o of morph)for(const [n,i] of Object.entries(o.morphTargetDictionary)){let v=0;if(n==='eyeBlinkLeft'||n==='eyeBlinkRight')v=blink;if(n==='mouthSmileLeft'||n==='mouthSmileRight')v=pleasure;if(n==='eyeSquintLeft'||n==='eyeSquintRight')v=pleasure*.3;o.morphTargetInfluences[i]=v}}
const qId=new THREE.Quaternion();let releasePosition=new THREE.Vector3(),releaseQuaternion=new THREE.Quaternion();
function bodyState(t){
 const clipT=Math.min(10.1,1+1.8*t)+.23*Math.max(0,t-(9.1/1.8));pose('Drink',clipT);setFace(t);
 // Relax the fingers as the bottle falls, checking the hand against the bottle.
 // Blend the arm toward an unburdened standing pose after the discard.
 const relax=ease(6.48,8.05,t),open=ease(5.95,6.23,t),pinky=ease(6.27,6.60,t),thumb=ease(6.42,6.80,t);
 for(const tr of tracks.Idle){if(tr.property!=='quaternion')continue;const n=tr.node.name;let w=0;
   if(['mixamorigRightShoulder','mixamorigRightArm','mixamorigRightForeArm','mixamorigRightHand'].includes(n))w=relax;
   else if(n.startsWith('mixamorigRightHandThumb'))w=thumb;
   else if(n.startsWith('mixamorigRightHandPinky'))w=pinky;
   else if(n.startsWith('mixamorigRightHand'))w=open;
   if(w>0){let q=new THREE.Quaternion().fromArray(tr.interp.evaluate(4+Math.max(0,t-7)));tr.node.quaternion.slerp(q,w)}
 }
 scene.updateMatrixWorld(true);
 const reach=ease(4.05,5.70,t)*(1-ease(6.42,7.80,t));
 const start=bonePoint(bottle);const desired=new THREE.Vector3(-.34,1.10,.18);let p=start.clone().lerp(desired,reach);
 if(reach>0.0001){
   ikPoint(bottle,p,12);
   // Gently bring the bottle upright as the hand approaches the open bin.
   const axis=new THREE.Vector3(0,1,0).applyQuaternion(bottle.getWorldQuaternion(new THREE.Quaternion())).normalize();let adjust=new THREE.Quaternion().setFromUnitVectors(axis,new THREE.Vector3(0,1,0));adjust.copy(qId).slerp(adjust,reach*.85);rotateWorld(hand,adjust);ikPoint(bottle,p,8);
 }
 let look=ease(3.95,5.15,t)*(1-ease(6.65,8.1,t));if(look>0){let turn=new THREE.Quaternion().setFromEuler(new THREE.Euler(.23*look,-.48*look,0,'XYZ'));rotateWorld(head,turn)}
 scene.updateMatrixWorld(true);
}
bodyState(6.20);releasePosition.copy(bonePoint(bottle));bottle.getWorldQuaternion(releaseQuaternion);
// Stop the falling bottle on the actual bin base instead of letting its bottom
// disappear through it. Include the tilt and the radius of every bottle mesh.
let lowestDropOffset=Infinity;for(const mesh of [body,bottom,label,neckRing,mouth]){mesh.updateMatrix();const a=mesh.geometry.attributes.position,p=new THREE.Vector3();for(let i=0;i<a.count;i++){p.fromBufferAttribute(a,i).applyMatrix4(mesh.matrix).applyQuaternion(releaseQuaternion);lowestDropOffset=Math.min(lowestDropOffset,p.y)}}
const dropRestY=.024-lowestDropOffset+.001;
function setFrame(t,render=true){
 t=THREE.MathUtils.clamp(t,0,8.9999);bodyState(t);
 let falling=t>=6.20;bottle.visible=!falling;dropped.visible=falling;
 if(falling){let dt=t-6.20;dropped.position.copy(releasePosition);dropped.position.y=Math.max(dropRestY,releasePosition.y-.5*3.7*dt*dt);dropped.quaternion.copy(releaseQuaternion);}
 let close=ease(4.15,5.0,t)*(1-ease(7.2,8.05,t)),finalClose=ease(7.30,8.10,t);camera.fov=31-2.5*close-12.5*finalClose;camera.updateProjectionMatrix();target.x=-.07*close+.21*finalClose;target.y=1.03+.35*finalClose;camera.lookAt(target);bgMat.uniforms.zoom.value=Math.tan(THREE.MathUtils.degToRad(31/2))/Math.tan(THREE.MathUtils.degToRad(camera.fov/2));bgMat.uniforms.shift.value=-.045*close+.10*finalClose;bgMat.uniforms.shiftY.value=.13*finalClose;
 fadeMat.opacity=ease(8.72,9,t);scene.updateMatrixWorld(true);if(render)draw();
 return {t,clipT:Math.min(10.1,1+1.8*t)+.23*Math.max(0,t-(9.1/1.8)),reach:ease(4.05,5.70,t)*(1-ease(6.42,7.80,t)),hand:v3(hand),object:v3(falling?dropped:bottle),bin:binPos.toArray(),release:releasePosition.toArray(),dropRestY,cameraFov:camera.fov}
}
// Sample actual posed mesh vertices. This is a vertex-based geometric check,
// not an exhaustive continuous triangle/triangle collision proof.
const checkMeshes=[];main.scene.traverse(o=>{if(!o.isSkinnedMesh||!o.visible||!o.geometry.attributes.skinIndex)return;let ii=o.geometry.attributes.skinIndex,ww=o.geometry.attributes.skinWeight,handIds=[];for(let i=0;i<ii.count;i++){let sum=0;for(let j=0;j<4;j++){let idx=ii.getComponent(i,j),w=ww.getComponent(i,j),n=o.skeleton.bones[idx]?.name||'';if(n.startsWith('mixamorigRightHand'))sum+=w}if(sum>.5)handIds.push(i)}checkMeshes.push({o,handIds})});
function bottleRad(y){if(y<-.104||y>.1005)return null;let a=profile;for(let i=1;i<a.length;i++)if(y<=a[i].y){let k=(y-a[i-1].y)/(a[i].y-a[i-1].y);let r=a[i-1].x+(a[i].x-a[i-1].x)*k;if(y>-.0115&&y<.0215)r=Math.max(r,.0272);return r}return .0117}
window.stats=(t)=>{
 const state=setFrame(t,false), obj=t<6.20?bottle:dropped;obj.updateWorldMatrix(true,true);let inv=obj.matrixWorld.clone().invert();let minBottle=Infinity,minBottleHand=Infinity,nInside=0,nInsideHand=0,minBinHand=Infinity,minGround=Infinity,closestBottle=null,closestHand=null,inside=[];
 let v=new THREE.Vector3(),w=new THREE.Vector3();
 for(const {o,handIds} of checkMeshes){o.skeleton.update();let isHand=new Set(handIds);for(let i=0;i<o.geometry.attributes.position.count;i++){
   o.getVertexPosition(i,v).applyMatrix4(o.matrixWorld);minGround=Math.min(minGround,v.y);w.copy(v).applyMatrix4(inv);const r=bottleRad(w.y);if(r!==null){const d=Math.hypot(w.x,w.z)-r;if(d<minBottle){minBottle=d;closestBottle={mesh:o.name,index:i,world:v.toArray(),local:w.toArray()}}if(d<0){nInside++;if(inside.length<8)inside.push({mesh:o.name,index:i,d,world:v.toArray(),local:w.toArray()})}if(isHand.has(i)){if(d<minBottleHand){minBottleHand=d;closestHand={mesh:o.name,index:i,world:v.toArray(),local:w.toArray()}}if(d<0)nInsideHand++}}
   if(isHand.has(i)){let dx=v.x-binPos.x,dz=v.z-binPos.z,rad=Math.hypot(dx,dz);let rimDistance=Math.hypot(rad-.207,v.y-topY)-.010;let sideDistance=Infinity;if(v.y>=0&&v.y<=topY){let sideR=.17+(.215-.17)*v.y/topY;sideDistance=Math.abs(rad-sideR)}minBinHand=Math.min(minBinHand,rimDistance,sideDistance)}
 }}
 let maxBottleOut=-Infinity,nBottleOut=0,minBottleBottom=Infinity;for(const mesh of [body,bottom,label,neckRing,mouth]){let a=mesh.geometry.attributes.position,tmp=new THREE.Vector3();mesh.updateWorldMatrix(true,false);for(let i=0;i<a.count;i++){tmp.fromBufferAttribute(a,i).applyMatrix4(obj.matrixWorld.clone().multiply(mesh.matrix));if(t>=6.20)minBottleBottom=Math.min(minBottleBottom,tmp.y);if(tmp.y<=topY&&tmp.y>=.015){let r=Math.hypot(tmp.x-binPos.x,tmp.z-binPos.z);let allowed=.17+(.215-.17)*tmp.y/topY-.009;let d=r-allowed;maxBottleOut=Math.max(maxBottleOut,d);if(d>0)nBottleOut++}}}
 const s=bonePoint(upper),e=bonePoint(fore),h=bonePoint(hand);const lf=bonePoint(main.scene.getObjectByName('mixamorigLeftFoot')),rf=bonePoint(main.scene.getObjectByName('mixamorigRightFoot'));return {...state,minBottle,minBottleHand,nInside,nInsideHand,minBinHand,minGround,closestBottle,closestHand,inside,maxBottleOut,nBottleOut,minBottleBottom,armLengths:[s.distanceTo(e),e.distanceTo(h)],feet:[lf.toArray(),rf.toArray()]};
};
// Supplement the vertex test with triangle edge/interior samples near the
// bottle. This is denser than vertex testing but is not exact mesh CCD.
window.triangleStats=(t)=>{
 setFrame(t,false);const obj=t<6.20?bottle:dropped,inv=obj.matrixWorld.clone().invert();let min=Infinity,hit=0,candidates=0,worst=null,v=new THREE.Vector3();
 for(const {o} of checkMeshes){o.skeleton.update();let n=o.geometry.attributes.position.count,vals=new Float64Array(n*3);for(let i=0;i<n;i++){o.getVertexPosition(i,v).applyMatrix4(o.matrixWorld).applyMatrix4(inv);vals[i*3]=v.x;vals[i*3+1]=v.y;vals[i*3+2]=v.z}
  const ind=o.geometry.index,ni=ind?ind.count:n;for(let j=0;j<ni;j+=3){let i1=(ind?ind.getX(j):j)*3,i2=(ind?ind.getX(j+1):j+1)*3,i3=(ind?ind.getX(j+2):j+2)*3;
   let ax=vals[i1],ay=vals[i1+1],az=vals[i1+2],bx=vals[i2],by=vals[i2+1],bz=vals[i2+2],cx=vals[i3],cy=vals[i3+1],cz=vals[i3+2];
   if(Math.min(ax,bx,cx)>.030||Math.max(ax,bx,cx)<-.030||Math.min(az,bz,cz)>.030||Math.max(az,bz,cz)<-.030||Math.min(ay,by,cy)>.101||Math.max(ay,by,cy)<-.105)continue;
   candidates++;
   for(const [u,vv] of [[.5,0],[.25,0],[.75,0],[0,.5],[0,.25],[0,.75],[.5,.5],[.25,.75],[.75,.25],[1/3,1/3]]){
    let k=1-u-vv,x=k*ax+u*bx+vv*cx,y=k*ay+u*by+vv*cy,z=k*az+u*bz+vv*cz,r=bottleRad(y);if(r===null)continue;let d=Math.hypot(x,z)-r;if(d<min){min=d;worst={mesh:o.name,tri:j/3,local:[x,y,z]}}if(d<0)hit++;
   }
  }
 }return {t,min,hit,candidates,worst}
};
window.vertexBones=(name,i)=>{let o=main.scene.getObjectByName(name),ii=o.geometry.attributes.skinIndex,ww=o.geometry.attributes.skinWeight;let z=[];for(let j=0;j<4;j++)z.push([o.skeleton.bones[ii.getComponent(i,j)]?.name,ww.getComponent(i,j)]);return z};window.fingerProbe=(name,t)=>{pose(name,t);let b=main.scene.getObjectByName('mixamorigRightHand');let inv=b.matrixWorld.clone().invert(),out={};for(const f of ['Thumb','Index','Middle','Ring','Pinky'])for(let i=1;i<=3;i++){let n='mixamorigRightHand'+f+i,o=main.scene.getObjectByName(n);if(o)out[n]={q:o.quaternion.toArray(),p:o.getWorldPosition(new THREE.Vector3()).applyMatrix4(inv).toArray()}}return out};window.clipTracks=()=>clips.Drink.tracks.map(x=>x.name);window.frame=setFrame;window.raw=(t)=>{pose('Drink',t);bottle.visible=true;dropped.visible=false;draw();return true};window.meta=()=>Object.fromEntries(Object.entries(clips).map(([n,c])=>[n,c.duration]));window.ready=true;window.frame(0);

