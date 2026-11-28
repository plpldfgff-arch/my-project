// Re-run the reproducible, approximate geometry checks for the 9-second film.
// Usage: node validate.cjs [output.json]
// Requires Playwright/Chromium and the scene dependencies described in the guide.
const fs=require('fs'),http=require('http'),path=require('path');
let chromium;try{({chromium}=require('playwright'))}catch(e){({chromium}=require('./.runtime/node_modules/playwright'))}
const root=path.resolve(__dirname,'..'),output=path.resolve(process.argv[2]||'validation_48fps.json');
const mime={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.png':'image/png','.glb':'model/gltf-binary'};
const server=http.createServer((req,res)=>{try{const rel=decodeURIComponent(new URL(req.url,'http://localhost').pathname).replace(/^\/+/,''),f=path.resolve(root,rel);if(!f.startsWith(root+path.sep)){res.writeHead(403);return res.end()}fs.readFile(f,(err,d)=>{if(err){res.writeHead(404);return res.end()}res.setHeader('Content-Type',mime[path.extname(f)]||'application/octet-stream');res.end(d)})}catch(e){res.writeHead(400);res.end()}});
(async()=>{
 await new Promise(r=>server.listen(0,'127.0.0.1',r));const browser=await chromium.launch({headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
 const page=await browser.newPage({viewport:{width:540,height:960}});page.on('pageerror',e=>console.error('BROWSER ERROR',e.stack));
 await page.goto(`http://127.0.0.1:${server.address().port}/${encodeURIComponent(path.basename(__dirname))}/index.html?w=540&h=960`);await page.waitForFunction(()=>window.ready,{timeout:120000});
 const frames=[];for(let i=0;i<432;i++){const t=i/48;frames.push(await page.evaluate(t=>({vertices:window.stats(t),triangleSamples:window.triangleStats(t)}),t));if(i%48===0)console.log('Checked',i,'of 432 time samples')}
 fs.writeFileSync(output,JSON.stringify({description:'Approximate vertex and triangle-sample tests, not exact continuous mesh collision detection.',sampleRateHz:48,samples:frames},null,2));
 console.log('Saved',output);await browser.close();server.close();
})().catch(e=>{console.error(e.stack||e);server.close();process.exit(1)});
