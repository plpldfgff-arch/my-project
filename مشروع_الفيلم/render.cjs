// Offline renderer: node render.cjs OUTPUT.mp4 [width] [height] [fps] [seconds] [start-time]
// Requires Playwright + Chromium and an FFmpeg binary. This feeds JPEG frames
// directly into FFmpeg, so thousands of temporary images are not needed.
const fs=require('fs'),http=require('http'),path=require('path'),{spawn}=require('child_process');
let chromium;
try{({chromium}=require('playwright'));}catch(e){({chromium}=require('/home/user/film_temp/browser/node_modules/playwright'));}
const dir=__dirname, output=path.resolve(process.argv[2]||'film_silent.mp4');
const W=Number(process.argv[3]||720),H=Number(process.argv[4]||1280),fps=Number(process.argv[5]||24),duration=Number(process.argv[6]||60),startTime=Number(process.argv[7]||0);
const ffmpeg=process.env.FFMPEG||'ffmpeg';
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.png':'image/png','.glb':'model/gltf-binary'};
const server=http.createServer((req,res)=>{
 try {const rel=decodeURIComponent(new URL(req.url,'http://localhost').pathname).replace(/^\/+/,''),p=path.resolve(dir,rel||'index.html');
 if(!p.startsWith(dir+path.sep)&&p!==dir){res.writeHead(403);return res.end();}
 fs.readFile(p,(err,data)=>{if(err){res.writeHead(404);return res.end();}res.setHeader('Content-Type',types[path.extname(p)]||'application/octet-stream');res.end(data);});
 }catch(e){res.writeHead(400);res.end();}
});
(async()=>{
 await new Promise(r=>server.listen(0,'127.0.0.1',r));const port=server.address().port;
 const browser=await chromium.launch({headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
 const page=await browser.newPage({viewport:{width:W,height:H},deviceScaleFactor:1});
 page.on('pageerror',err=>console.error('Browser error:',err));
 await page.goto(`http://127.0.0.1:${port}/index.html?w=${W}&h=${H}`);
 await page.waitForFunction(()=>window.ready,{timeout:120000});
 let lastErr='';const enc=spawn(ffmpeg,['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-vcodec','mjpeg','-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','19','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',output],{stdio:['pipe','ignore','pipe']});
 enc.stderr.on('data',d=>{lastErr+=d.toString();if(lastErr.length>5000)lastErr=lastErr.slice(-5000)});
 enc.stdin.on('error',err=>console.error('Encoder pipe:',err.message));
 const finished=new Promise((resolve,reject)=>{enc.on('error',reject);enc.on('close',code=>code===0?resolve():reject(Error(`FFmpeg exit ${code}: ${lastErr}`)));});
 const n=Math.round(fps*duration),start=Date.now();
 console.log(`Rendering ${n} frames at ${W}x${H}, ${fps} fps to ${output}`);
 for(let i=0;i<n;i++){
  const b64=await page.evaluate(t=>{window.frame(t);return document.querySelector('canvas').toDataURL('image/jpeg',0.94).split(',')[1]},startTime+i/fps);
  if(!enc.stdin.write(Buffer.from(b64,'base64')))await new Promise((resolve,reject)=>{const ok=()=>{enc.stdin.off('error',bad);resolve()};const bad=e=>{enc.stdin.off('drain',ok);reject(e)};enc.stdin.once('drain',ok);enc.stdin.once('error',bad)});
  if((i+1)%120===0 || i+1===n)console.log(`Frame ${i+1}/${n} (film ${(i+1)/fps}s), elapsed ${((Date.now()-start)/1000).toFixed(1)}s`);
 }
 enc.stdin.end();await finished;await browser.close();server.close();console.log('VIDEO_RENDER_COMPLETE');
})().catch(err=>{console.error(err.stack||err);server.close();process.exit(1)});
