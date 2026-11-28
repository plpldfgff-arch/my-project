import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const query=new URLSearchParams(location.search);
const W=Number(query.get('w')||540),H=Number(query.get('h')||960);
const canvas=document.getElementById('film');
const renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:false,preserveDrawingBuffer:true,powerPreference:'low-power'});
renderer.setPixelRatio(1);renderer.setSize(W,H,false);renderer.outputColorSpace=THREE.SRGBColorSpace;
renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.05;
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;renderer.autoClear=false;

const bgScene=new THREE.Scene(), bgCamera=new THREE.OrthographicCamera(-1,1,1,-1,0,2);bgCamera.position.z=1;
const texLoader=new THREE.TextureLoader();
const [day,night]=await Promise.all(['استوديو_الغرفة.png','استوديو_الغرفة_ليلًا.png'].map(p=>texLoader.loadAsync(encodeURI(p))));
for(const t of [day,night]){t.colorSpace=THREE.SRGBColorSpace;t.minFilter=THREE.LinearFilter;t.magFilter=THREE.LinearFilter;}
const bgMat=new THREE.ShaderMaterial({uniforms:{day:{value:day},night:{value:night},mixing:{value:0},zoom:{value:1},fade:{value:1},clock:{value:9}},depthTest:false,depthWrite:false,
 vertexShader:'varying vec2 vUv; void main(){ vUv=uv; gl_Position=vec4(position,1.0); }',
 fragmentShader:`uniform sampler2D day;uniform sampler2D night;uniform float mixing;uniform float zoom;uniform float fade;uniform float clock;varying vec2 vUv;
 float stroke(vec2 p,vec2 v,float len,float thickness){float q=clamp(dot(p,v),0.0,len);return 1.0-smoothstep(thickness,thickness+.0015,length(p-v*q));}
 void main(){
   vec2 uv=(vUv-0.5)/zoom+0.5;vec3 d=texture2D(day,uv).rgb;vec3 n=texture2D(night,uv).rgb;vec3 col=mix(d,n,mixing);
   // A small numberless clock makes the time-lapse legible without captions.
   vec2 p=(uv-vec2(.72,.76))*vec2(1.,1.7777778);float r=length(p);
   float halo=1.-smoothstep(.053,.061,r);col=mix(col,col*.70,halo*.40);
   float rim=1.-smoothstep(.050,.052,r);col=mix(col,mix(vec3(.20,.14,.10),vec3(.065,.07,.08),mixing),rim);
   float dial=1.-smoothstep(.043,.045,r);col=mix(col,mix(vec3(.82,.76,.65),vec3(.27,.28,.26),mixing),dial);
   float angle=atan(p.x,p.y);float ticks=1.-smoothstep(.028,.055,abs(mod(angle+3.14159265/12.,3.14159265/6.)-3.14159265/12.));
   ticks*=smoothstep(.036,.038,r)*(1.-smoothstep(.040,.042,r));
   float minute=clock*6.283185307;float hour=clock*6.283185307/12.;
   float hands=max(stroke(p,vec2(sin(minute),cos(minute)),.034,.0017),stroke(p,vec2(sin(hour),cos(hour)),.024,.0024));
   float ink=clamp(ticks+hands+(1.-smoothstep(.002,.003,r)),0.,1.)*dial;
   col=mix(col,mix(vec3(.13,.11,.09),vec3(.055,.06,.065),mixing),ink);
   gl_FragColor=vec4(col*fade,1.0);
   #include <colorspace_fragment>
 }` });
bgScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),bgMat));

const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(34,W/H,.05,100);
camera.position.set(2.2,1.72,5.3);const target=new THREE.Vector3(0,1.06,0);camera.lookAt(target);
const hemi=new THREE.HemisphereLight(0xf8f4ed,0x5e4635,.9);scene.add(hemi);
const sun=new THREE.DirectionalLight(0xffe0b4,2.0);sun.position.set(-2.4,4.3,3.8);scene.add(sun);sun.castShadow=true;
sun.shadow.mapSize.set(1024,1024);sun.shadow.camera.left=-3;sun.shadow.camera.right=3;sun.shadow.camera.top=3;sun.shadow.camera.bottom=-3;sun.shadow.camera.near=.1;sun.shadow.camera.far=20;sun.shadow.bias=-.0004;sun.shadow.normalBias=.015;
const fill=new THREE.DirectionalLight(0xd8e8ff,.75);fill.position.set(3,2,-3);scene.add(fill);
const warm=new THREE.PointLight(0xffb25b,0,5,2);warm.position.set(-.62,1.7,.15);scene.add(warm);
const floor=new THREE.Mesh(new THREE.PlaneGeometry(20,20),new THREE.ShadowMaterial({color:0x291d16,opacity:.26}));floor.rotation.x=-Math.PI/2;floor.position.y=.004;floor.receiveShadow=true;scene.add(floor);
const mat=(c,rough=.82,metal=0)=>new THREE.MeshStandardMaterial({color:c,roughness:rough,metalness:metal});
// Subtle oak grain helps the physical tabletop sit with the room plate.
const grain=document.createElement('canvas');grain.width=512;grain.height=512;const gg=grain.getContext('2d');gg.fillStyle='#856348';gg.fillRect(0,0,512,512);let seed=84721;const rand=()=>((seed=(seed*16807)%2147483647)/2147483647);
for(let i=0;i<420;i++){const y=rand()*512;gg.strokeStyle=rand()>.45?'rgba(46,28,20,0.08)':'rgba(242,208,163,0.065)';gg.lineWidth=.3+rand()*1.7;gg.beginPath();gg.moveTo(0,y);gg.bezierCurveTo(160,y+8*rand()-4,350,y+8*rand()-4,512,y+8*rand()-4);gg.stroke();}
const woodTex=new THREE.CanvasTexture(grain);woodTex.colorSpace=THREE.SRGBColorSpace;
const wood=mat(0xffffff,.72);wood.map=woodTex;const edge=mat(0x3d2e26),frame=mat(0x303137,.6,.4),white=mat(0xe7e0d0),paper=mat(0xf0ead8),dark=mat(0x191e20),silver=mat(0x7d8283,.55,.25);
const box=(w,h,d,m,x,y,z,parent=scene)=>{const o=new THREE.Mesh(new THREE.BoxGeometry(w,h,d),m);o.position.set(x,y,z);o.castShadow=true;o.receiveShadow=true;parent.add(o);return o};
const table=new THREE.Group();scene.add(table);table.position.set(-.05,0,.12);
box(1.22,.06,.68,wood,0,.83,0,table);box(1.24,.018,.7,edge,0,.795,0,table);
for(const x of [-.54,.54])for(const z of [-.27,.27])box(.035,.78,.035,frame,x,.39,z,table);
// KNOWN DEFECT, reported by the user: the man's working hand penetrated the
// laptop in the deleted film. This remains unfixed because the user explicitly
// requested no remake. Before reusing this setup in any future film, align
// shoulder/elbow/wrist/fingers to the intended surface and validate hand/object
// contact and non-penetration per frame (including subframes and camera views).
// laptop base and tilted screen; tiny unlabelled keys.
const laptop=new THREE.Group();laptop.position.set(-.18,.869,-.18);table.add(laptop);
box(.43,.018,.30,dark,0,0,0,laptop);const screen=box(.43,.27,.019,dark,0,.137,.13,laptop);screen.rotation.x=.15;
const display=box(.398,.238,.004,new THREE.MeshBasicMaterial({color:0x87a5b2}),0,.143,.118,laptop);display.rotation.x=.15;laptop.rotation.y=-.15;
for(let i=0;i<7;i++)for(let j=0;j<3;j++)box(.038,.003,.018,silver,-.16+i*.051,.011,-.02+j*.026,laptop);
// Unlettered papers: the growing pressure is a pile, not written labels.
for(let i=0;i<7;i++){const p=box(.27,.004,.19,paper,.31,.872+i*.004,-.06,table);p.rotation.y=(i-3)*.03;}
const ink=mat(0xa6a49b),redSeal=mat(0xb25e50);for(let i=0;i<4;i++)box(.10,.001,.003,ink,.28,.901,-.11+i*.026,table);
box(.026,.001,.020,redSeal,.39,.901,-.035,table);
const cup=new THREE.Mesh(new THREE.CylinderGeometry(.045,.039,.11,24),new THREE.MeshStandardMaterial({color:0xdfd5c6,roughness:.4}));cup.position.set(.49,.927,.14);cup.castShadow=true;table.add(cup);
const handle=new THREE.Mesh(new THREE.TorusGeometry(.034,.008,8,22,Math.PI*1.5),white);handle.position.set(.538,.935,.14);handle.rotation.y=Math.PI/2;table.add(handle);
// A real chair, placed to meet the captured sitting motion rather than a floating seat.
const chair=new THREE.Group();scene.add(chair);chair.position.set(-.23,0,-.68);
const upholstery=mat(0x3c403f,.9),chairMetal=mat(0x292e31,.65,.2);
box(.50,.075,.47,upholstery,0,.52,0,chair);box(.50,.58,.065,upholstery,0,.84,-.22,chair);
for(const x of [-.19,.19])for(const z of [-.17,.17])box(.032,.49,.032,chairMetal,x,.245,z,chair);
// Practical lamp
box(.15,.02,.11,frame,-.49,.87,.20,table);const pole=box(.025,.36,.025,frame,-.49,1.04,.20,table);pole.rotation.z=.12;
const shade=new THREE.Mesh(new THREE.ConeGeometry(.10,.12,24,1,true),new THREE.MeshStandardMaterial({color:0x454441,side:THREE.DoubleSide,roughness:.7}));shade.position.set(-.51,1.26,.20);shade.rotation.z=Math.PI;table.add(shade);
const lampGlow=new THREE.Mesh(new THREE.SphereGeometry(.029,12,8),new THREE.MeshBasicMaterial({color:0xffc77e}));lampGlow.position.set(-.51,1.22,.20);table.add(lampGlow);

const loader=new GLTFLoader();
async function actor(model,motions,outfit){
 const [main,extra]=await Promise.all([loader.loadAsync(encodeURI(model)),loader.loadAsync(encodeURI(motions))]);
 const root=new THREE.Group();root.add(main.scene);scene.add(root);
 const visible={original:['Outfit_original','Skin_original'],shirt:['Top_shirt','Skin_shirt','Trousers','Shoes'],formal:['Outfit_formal','Skin_formal']};
 const all=new Set(Object.values(visible).flat());const chosen=new Set(visible[outfit]);let morph=[];
 main.scene.traverse(o=>{
  if(!o.isMesh)return; if(all.has(o.name))o.visible=chosen.has(o.name);
  o.castShadow=true;o.receiveShadow=true;o.frustumCulled=false;
  if(o.name==='Hair'){o.material.transparent=false;o.material.alphaTest=.45;o.material.side=THREE.DoubleSide;o.material.depthWrite=true;}
  if(o.name==='Trousers')o.material.color.multiply(new THREE.Color('#344355'));
  if(o.name==='Top_shirt')o.material.color.multiply(new THREE.Color('#d3ddd8'));
  // The Rocketbox export contains 52 facial morphs on several meshes. Keep only
  // the expressions needed in the film, and none on garments/hands. This avoids
  // huge morph textures on software-rendered WebGL without changing the rig.
  if(o.morphTargetDictionary){
   const wanted=['eyeBlinkLeft','eyeBlinkRight','browInnerUp','browDownLeft','browDownRight',
     'mouthFrownLeft','mouthFrownRight','mouthSmileLeft','mouthSmileRight',
     'eyeSquintLeft','eyeSquintRight','mouthPressLeft','mouthPressRight'];
   const keys=(o.name==='Body'||o.name==='Hair')?wanted.filter(k=>k in o.morphTargetDictionary):[];
   const indices=keys.map(k=>o.morphTargetDictionary[k]);
   for(const key of Object.keys(o.geometry.morphAttributes))o.geometry.morphAttributes[key]=indices.map(i=>o.geometry.morphAttributes[key][i]);
   if(keys.length){o.morphTargetDictionary=Object.fromEntries(keys.map((k,i)=>[k,i]));o.morphTargetInfluences=keys.map(()=>0);morph.push(o);}
   else{o.geometry.morphAttributes={};o.morphTargetDictionary=undefined;o.morphTargetInfluences=undefined;}
  }
 });
 const mixer=new THREE.AnimationMixer(main.scene);const clips={};for(const c of main.animations)clips[c.name]=c;for(const c of extra.animations)clips[c.name]=c;
 const actions={};for(const [name,c] of Object.entries(clips)){const a=mixer.clipAction(c);a.play();a.paused=true;a.enabled=false;actions[name]=a;}
 return {root,mesh:main.scene,mixer,clips,actions,morph};
}
const man=await actor('رجل_خفيف.glb','حركات_الرجل.glb','shirt');
const woman=await actor('امرأة_خفيفة.glb','حركات_المرأة.glb','original');
man.root.position.set(-.23,0,-.22);woman.root.position.set(.55,0,-.38);woman.root.rotation.y=-.40;
// Place all table-seated captures at the actual end of the sitting-down capture.
// Only the root's translation is shifted. Joint rotations and limb lengths are
// untouched; different postures are blended rather than snapped.
const hipTrack=clip=>clip.tracks.find(t=>t.name==='mixamorigHips.position');
// The source walk moves its hips 1.45 m across each cycle. Remove that
// root translation (keep the vertical bob and lateral sway); actual travel is
// driven by the continuous path below, otherwise the loop jumps backward.
const walkHip=hipTrack(woman.clips.Walk), walkStart=new THREE.Vector3().fromArray(walkHip.createInterpolant().evaluate(0));
const walkEnd=new THREE.Vector3().fromArray(walkHip.createInterpolant().evaluate(woman.clips.Walk.duration-.00001));
for(let i=0;i<walkHip.times.length;i++){const u=clamp01(walkHip.times[i]/woman.clips.Walk.duration);walkHip.values[i*3]-=lerp0(walkStart.x,walkEnd.x,u);walkHip.values[i*3+2]-=lerp0(walkStart.z,walkEnd.z,u);}
function clamp01(x){return Math.max(0,Math.min(1,x));}function lerp0(a,b,x){return a+(b-a)*x;}
const endTrack=hipTrack(man.clips.SitDown);const endPos=new THREE.Vector3().fromArray(endTrack.createInterpolant().evaluate(man.clips.SitDown.duration-.001));
for(const name of ['SitIdle','Yawn','Weary']){
 const tr=hipTrack(man.clips[name]);const start=new THREE.Vector3().fromArray(tr.createInterpolant().evaluate(0));const delta=endPos.clone().sub(start);
 for(let i=0;i<tr.values.length;i+=3){tr.values[i]+=delta.x;tr.values[i+1]+=delta.y;tr.values[i+2]+=delta.z;}
}
function pose(a,arr){
 for(const v of Object.values(a.actions)){v.enabled=false;v.setEffectiveWeight(0)}
 for(const [name,t,w=1] of arr){const v=a.actions[name];if(!v){console.warn('unknown clip',name);continue;}v.enabled=true;v.paused=true;v.time=Math.max(0,Math.min(v.getClip().duration-.00001,t));v.setEffectiveWeight(w);}
 a.mixer.update(0);
}
function face(a,targets={}){for(const mesh of a.morph){for(const [n,i] of Object.entries(mesh.morphTargetDictionary)){mesh.morphTargetInfluences[i]=targets[n]||0}}}
const blackScene=new THREE.Scene();const blackMat=new THREE.MeshBasicMaterial({color:0x000000,transparent:true,opacity:0,depthTest:false,depthWrite:false});blackScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),blackMat));
function show(){renderer.clear();renderer.render(bgScene,bgCamera);renderer.clearDepth();renderer.render(scene,camera);if(blackMat.opacity>.0001){renderer.clearDepth();renderer.render(blackScene,bgCamera)}}
const clamp=x=>Math.max(0,Math.min(1,x));
function ease(a,b,t){const q=clamp((t-a)/(b-a));return q*q*(3-2*q)}
const lerp=(a,b,x)=>a+(b-a)*x;
const cycle=(t,d)=>((t%d)+d)%d;
// The capture covers ~1.45 m in one 1.2-s step cycle. Tie its phase to the
// travelled distance, not the clock, to limit sliding as the path eases.
const walkPhase=p=>p*1.15*woman.clips.Walk.duration/1.45;
function blinking(t,offset){const d=Math.abs(cycle(t+offset,4.7)-2.0);return clamp(1-d/.10)}

// One continuous room, photographed-style plate with actual articulated people
// and furniture. Scene time is deterministic: one call per requested frame.
window.frame=(t)=>{
 t=Math.max(0,Math.min(60,t));
 const nightMix=ease(20,37,t), close=ease(27,34,t)*(1-ease(41,49,t));
 bgMat.uniforms.mixing.value=nightMix;bgMat.uniforms.clock.value=9+14*ease(2,37,t);
 camera.fov=34-9*close-2*ease(52,58,t);camera.updateProjectionMatrix();camera.lookAt(target);
 bgMat.uniforms.zoom.value=Math.tan(THREE.MathUtils.degToRad(17))/Math.tan(THREE.MathUtils.degToRad(camera.fov/2));
 sun.intensity=lerp(2.0,.42,nightMix);hemi.intensity=lerp(.9,.47,nightMix);fill.intensity=lerp(.75,.36,nightMix);
 warm.intensity=lerp(0,2.9,ease(25,35,t));floor.material.opacity=lerp(.26,.13,nightMix);
 blackMat.opacity=1-ease(0,.65,t)+ease(59.2,60,t);blackMat.opacity=clamp(blackMat.opacity);
 man.root.visible=true;man.root.position.set(-.23,0,-.22);man.root.rotation.y=0;
 // Work, respond to demands, sit, yawn and become thoughtful. Crossfades
 // blend actual skeletal captures, not whole-image warps.
 const workT=cycle(t+2,man.clips.Work.duration);
 if(t<21.3){
  const think=ease(10.6,11.8,t)*(1-ease(15.8,17.0,t));
  pose(man,think>0?[["Work",workT,1-think],["Think",Math.max(0,t-9.5),think]]:[["Work",workT,1]]);
 }else if(t<25.6){
  const into=ease(21.3,22.15,t),out=ease(24.4,25.6,t);
  const sitT=Math.max(0,Math.min(man.clips.SitDown.duration-.001,t-21.7));
  if(out>0)pose(man,[["SitDown",sitT,1-out],["SitIdle",Math.max(0,t-24.4),out]]);
  else pose(man,[["Work",workT,1-into],["SitDown",sitT,into]]);
 }else if(t<32){pose(man,[["SitIdle",t-24.4,1]]);
 }else if(t<38.5){
  const x=ease(32,33,t);pose(man,[["SitIdle",Math.min(t-24.4,11.99),1-x],["Yawn",t-32,x]]);
 }else if(t<49){
  const x=ease(38.5,39.7,t);pose(man,[["Yawn",Math.min(man.clips.Yawn.duration-.001,t-32),1-x],["Weary",t-38.5,x]]);
 }else{
  const x=ease(49,51,t);pose(man,[["Weary",Math.min(man.clips.Weary.duration-.001,t-38.5),1-x],["SitIdle",Math.max(0,t-49),x]]);
 }
 const strain=ease(26,39,t)*(1-.5*ease(49,56,t));const bm=blinking(t,.6);
 const relief=ease(52,57,t);
 face(man,{browInnerUp:.22*strain,mouthFrownLeft:.22*strain,mouthFrownRight:.22*strain,
   mouthSmileLeft:.08*relief,mouthSmileRight:.08*relief,
   eyeSquintLeft:.13*strain,eyeSquintRight:.13*strain,eyeBlinkLeft:bm,eyeBlinkRight:bm});
 // A small head turn toward her after she begins to help, around the real neck joint.
 const glance=ease(50.5,53.5,t);
 if(glance>0){const head=man.mesh.getObjectByName('mixamorigHead');head.parent.updateWorldMatrix(true,false);const pq=head.parent.getWorldQuaternion(new THREE.Quaternion());
  const turn=new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,1,0),.55*glance);const local=pq.clone().invert().multiply(turn).multiply(pq);head.quaternion.premultiply(local);}
 // She enters, gestures insistently at the workload, exits, later returns and
 // notices his fatigue, then leans over the papers to share the work.
 woman.root.visible=(t>=6&&t<=20.3)||(t>=41&&t<59.95);
 if(woman.root.visible){
  let x=.55,yaw=-1.06;
  if(t<9){
   x=lerp(1.70,.55,ease(6,8.7,t));yaw=lerp(-Math.PI/2,-1.06,ease(8,9,t));
   const f=ease(8.1,9,t);pose(woman,[["Walk",walkPhase(ease(6,8.7,t)),1-f],["Argue",6+Math.max(0,t-8),f]]);
  }else if(t<17.4){pose(woman,[["Argue",6+(t-8),1]]);
  }else if(t<20.3){
   x=lerp(.55,1.70,ease(17.5,20.1,t));yaw=lerp(-1.06,Math.PI/2,ease(17.4,18.3,t));
   const f=ease(17.4,18.2,t);pose(woman,[["Argue",6+(t-8),1-f],["Walk",walkPhase(ease(17.5,20.1,t)),f]]);
  }else if(t<45){
   x=lerp(1.70,.55,ease(41,43.8,t));yaw=lerp(-Math.PI/2,-1.18,ease(43.5,44.8,t));
   const f=ease(43.8,45,t);pose(woman,[["Walk",walkPhase(ease(41,43.8,t)),1-f],["Listen",5+Math.max(0,t-43.8),f]]);
  }else if(t<49){yaw=-1.18;pose(woman,[["Listen",5+(t-43.8),1]]);
  }else{
   yaw=-1.18;const f=ease(49,51,t);pose(woman,[["Listen",10.2+Math.min(2,t-49),1-f],["Work",5+Math.max(0,t-49),f]]);
  }
  woman.root.position.set(x,0,-.38);woman.root.rotation.y=yaw;
  const insist=ease(8.4,10.4,t)*(1-ease(16.4,18.3,t));const regret=ease(43,47,t)*(1-ease(50,56,t));const bw=blinking(t,2.1);
  face(woman,{browDownLeft:.55*insist,browDownRight:.55*insist,mouthPressLeft:.30*insist,mouthPressRight:.30*insist,
    browInnerUp:.28*regret,mouthFrownLeft:.20*regret,mouthFrownRight:.20*regret,
    mouthSmileLeft:.10*ease(53,58,t),mouthSmileRight:.10*ease(53,58,t),eyeBlinkLeft:bw,eyeBlinkRight:bw});
 }
 show();
};
window.test=(who,clip,t,opts={})=>{
 man.root.visible=who!=='female';woman.root.visible=who!=='male';table.visible=opts.table!==false;
 const a=who==='female'?woman:man;pose(a,[[clip,t,1]]);face(a,opts.face||{});bgMat.uniforms.mixing.value=opts.night||0;
 if(opts.angle!==undefined){camera.position.set(opts.angle,1.72,5.3);camera.lookAt(target)}
 show();return {duration:a.clips[clip].duration, tracks:a.clips[clip].tracks.length};
};
window.meta=()=>({male:Object.fromEntries(Object.entries(man.clips).map(([k,v])=>[k,v.duration])),female:Object.fromEntries(Object.entries(woman.clips).map(([k,v])=>[k,v.duration])),renderer:renderer.info.render});
window.actorData=()=>({male:man.root.position.toArray(),female:woman.root.position.toArray(),bones:['mixamorigHips','mixamorigHead','mixamorigRightHand','mixamorigLeftHand','mixamorigLeftFoot','mixamorigRightFoot'].map(name=>{const o=man.mesh.getObjectByName(name);return [name,o?.getWorldPosition(new THREE.Vector3()).toArray(),o?.getWorldQuaternion(new THREE.Quaternion()).toArray()]})});
window.surfaceStats=()=>{scene.updateMatrixWorld(true);return [man,woman].map(a=>{const results=[];a.mesh.traverse(o=>{if(!o.isSkinnedMesh||!o.visible)return;o.skeleton.update();let lowest=Infinity,count=0;const v=new THREE.Vector3();for(let i=0;i<o.geometry.attributes.position.count;i++){o.getVertexPosition(i,v).applyMatrix4(o.matrixWorld);lowest=Math.min(lowest,v.y);count++}results.push([o.name,lowest,count])});return results})};
window.inspectClip=(name,t)=>{const c=man.clips[name];return c.tracks.filter(a=>a.name.includes('Hips')).map(a=>[a.name,Array.from(a.createInterpolant().evaluate(t))])};
window.inspectActorClip=(who,name)=>{const c=(who==='woman'?woman:man).clips[name];return {duration:c.duration,tracks:c.tracks.filter(a=>a.name.toLowerCase().includes('hips')).map(a=>({name:a.name,values:[0,.2,.4,.6,.8,1].map(q=>Array.from(a.createInterpolant().evaluate(q*(c.duration-.00001))))}))}};
window.testBoth=(config)=>{
 const a=config.man||['Work',3], b=config.woman||['Argue',8];man.root.visible=config.man!==false;woman.root.visible=config.woman!==false;
 if(man.root.visible)pose(man,[[a[0],a[1],1]]);if(woman.root.visible)pose(woman,[[b[0],b[1],1]]);
 if(config.mpos)man.root.position.fromArray(config.mpos);if(config.wpos)woman.root.position.fromArray(config.wpos);
 if(config.myaw!==undefined)man.root.rotation.y=config.myaw;if(config.wyaw!==undefined)woman.root.rotation.y=config.wyaw;
 if(config.eye)camera.position.fromArray(config.eye);if(config.target)target.fromArray(config.target);camera.lookAt(target);
 if(config.fov){camera.fov=config.fov;camera.updateProjectionMatrix()};table.visible=config.table!==false;
 bgMat.uniforms.mixing.value=config.night||0;show();return window.actorData();
};
window.ready=true;window.test('male','Work',3,{table:true});
