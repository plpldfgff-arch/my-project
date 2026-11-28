// Deterministic offline renderer for the 9-second 3D park film.
// Node + Playwright + Chromium + FFmpeg/libx264 are required.
// Usage: FFMPEG=/path/to/ffmpeg node render.cjs output_silent.mp4 [W H fps]
// The local HTTP root is the parent workspace because this scene reuses the
// lightweight Rocketbox model and Three.js under ../مشروع_الفيلم/.
const fs=require('fs'),http=require('http'),path=require('path'),{spawn}=require('child_process');
let chromium;try{({chromium}=require('playwright'))}catch(e){({chromium}=require('./.runtime/node_modules/playwright'))}
const root=path.resolve(__dirname,'..');
const out=path.resolve(process.argv[2]||'silent.mp4');
const W=Number(process.argv[3]||720),H=Number(process.argv[4]||1280),fps=Number(process.argv[5]||24),duration=9;
const ffmpeg=process.env.FFMPEG||'ffmpeg';
const mime={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.png':'image/png','.glb':'model/gltf-binary'};
const server=http.createServer((req,res)=>{try{
  let rel=decodeURIComponent(new URL(req.url,'http://localhost').pathname).replace(/^\/+/,''),file=path.resolve(root,rel);
  if(!file.startsWith(root+path.sep)){res.writeHead(403);return res.end()}
  fs.readFile(file,(err,data)=>{if(err){res.writeHead(404);return res.end()}res.setHeader('Content-Type',mime[path.extname(file)]||'application/octet-stream');res.end(data)})
}catch(e){res.writeHead(400);res.end()}});
(async()=>{
 await new Promise(r=>server.listen(0,'127.0.0.1',r));const port=server.address().port;
 const browser=await chromium.launch({headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
 const page=await browser.newPage({viewport:{width:W,height:H},deviceScaleFactor:1});page.on('pageerror',err=>console.error('BROWSER ERROR',err.stack));
 await page.goto(`http://127.0.0.1:${port}/${encodeURIComponent(path.basename(__dirname))}/index.html?w=${W}&h=${H}`);
 await page.waitForFunction(()=>window.ready,{timeout:120000});
 const enc=spawn(ffmpeg,['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-vcodec','mjpeg','-i','pipe:0','-an','-c:v','libx264','-preset','medium','-crf','18','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',out],{stdio:['pipe','ignore','pipe']});
 let stderr='';enc.stderr.on('data',d=>{stderr=(stderr+d.toString()).slice(-8000)});
 const finish=new Promise((resolve,reject)=>{enc.on('error',reject);enc.on('close',code=>code===0?resolve():reject(Error(`FFmpeg exit ${code}: ${stderr}`)))});
 enc.stdin.on('error',err=>console.error('Encoder pipe error',err.message));
 const n=Math.round(fps*duration),start=Date.now();console.log(`Rendering ${n} frames: ${W}x${H}, ${fps} fps, ${duration}s`);
 for(let i=0;i<n;i++){
  let b64=await page.evaluate(t=>{window.frame(t);return document.querySelector('canvas').toDataURL('image/jpeg',0.96).split(',')[1]},i/fps);
  if(!enc.stdin.write(Buffer.from(b64,'base64')))await new Promise((resolve,reject)=>{const ok=()=>{enc.stdin.off('error',bad);resolve()},bad=e=>{enc.stdin.off('drain',ok);reject(e)};enc.stdin.once('drain',ok);enc.stdin.once('error',bad)});
  if((i+1)%24===0||i+1===n)console.log(`Frame ${i+1}/${n}, elapsed ${((Date.now()-start)/1000).toFixed(1)}s`);
 }
 enc.stdin.end();await finish;await browser.close();server.close();console.log('RENDER COMPLETE',out);
})().catch(err=>{console.error(err.stack||err);server.close();process.exit(1)});
