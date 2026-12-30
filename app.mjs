import {FaceLandmarker, FilesetResolver} from './vision_bundle.mjs';
const $=id=>document.getElementById(id);
const view=$('view'), ctx=view.getContext('2d'), video=$('video');
const layer=document.createElement('canvas'), paint=layer.getContext('2d');
const sourceCanvas=$('source'), sc=sourceCanvas.getContext('2d');
let detector, vertices=[], triangles=[], texcoords=[], uvTriangles=[], photo, photoPoints, flag, flagPoints;
let running=false, stream, frame=0, lastTime=-1, livePoints=null, calibrating=false, clicks=[];
const anchors=[33,263,1,61,291,10,152];
const names=['畫面左側眼睛外眼角','畫面右側眼睛外眼角','鼻尖','畫面左側嘴角','畫面右側嘴角','額頭上緣中央','下巴底端'];
function status(s){$('status').textContent=s}
function loadImage(url){return new Promise((resolve,reject)=>{let im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src=url})}
function parseObj(s){
 for(const line of s.split(/\r?\n/)){
  const a=line.trim().split(/\s+/);
  if(a[0]==='v') vertices.push(a.slice(1,4).map(Number));
  if(a[0]==='vt') texcoords.push(a.slice(1,3).map(Number));
  if(a[0]==='f'){const f=a.slice(1).map(x=>Number(x.split('/')[0])-1);let t=a.slice(1).map(x=>Number(x.split('/')[1])-1);for(let j=1;j+1<f.length;j++){triangles.push([f[0],f[j],f[j+1]]);uvTriangles.push([t[0],t[j],t[j+1]])}}
 }
}
// Least-squares affine mapping from canonical face coordinates to photo pixels.
function fit(ids, pts){
 const m=Array.from({length:3},()=>[0,0,0,0,0]);
 ids.forEach((id,i)=>{let [x,y]=vertices[id],v=[x,y,1];for(let r=0;r<3;r++){for(let c=0;c<3;c++)m[r][c]+=v[r]*v[c];m[r][3]+=v[r]*pts[i][0];m[r][4]+=v[r]*pts[i][1]}});
 for(let k=0;k<3;k++){let p=k;for(let r=k+1;r<3;r++)if(Math.abs(m[r][k])>Math.abs(m[p][k]))p=r;[m[k],m[p]]=[m[p],m[k]];let d=m[k][k];if(Math.abs(d)<1e-8)throw Error('對齊點過於接近');for(let c=k;c<5;c++)m[k][c]/=d;for(let r=0;r<3;r++)if(r!==k){let q=m[r][k];for(let c=k;c<5;c++)m[r][c]-=q*m[k][c]}}
 return vertices.map(([x,y])=>[x*m[0][3]+y*m[1][3]+m[2][3],x*m[0][4]+y*m[1][4]+m[2][4]]);
}
function makeFlag(){
 flag=document.createElement('canvas');flag.width=768;flag.height=960;let c=flag.getContext('2d');
 ['#1646c7','#f4f4f2','#ed263d'].forEach((color,i)=>{c.fillStyle=color;c.fillRect(i*256,0,256,960)});
 let xs=vertices.map(v=>v[0]),ys=vertices.map(v=>v[1]),xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);
 flagPoints=vertices.map(([x,y])=>[24+(x-xmin)/(xmax-xmin)*720,24+(ymax-y)/(ymax-ymin)*912]);
}
function detectPhoto(){
 photoPoints=null;
 for(const pad of [0,.25,.5]){
  try{
   let c=document.createElement('canvas'),w=photo.naturalWidth,h=photo.naturalHeight,scale=Math.min(1,1200/Math.max(w,h));
   c.width=Math.round(w*scale*(1+2*pad));c.height=Math.round(h*scale*(1+2*pad));
   let g=c.getContext('2d');g.fillStyle='#888';g.fillRect(0,0,c.width,c.height);g.drawImage(photo,w*scale*pad,h*scale*pad,w*scale,h*scale);
   let result=detector.detect(c).faceLandmarks[0];
   if(result && result.length>=468){photoPoints=result.slice(0,468).map(p=>[(p.x*c.width-w*scale*pad)/scale,(p.y*c.height-h*scale*pad)/scale]);return true}
  }catch(e){console.warn(e)}
 }
 return false;
}
const ready=(async()=>{
  const [obj,im]=await Promise.all([fetch('./face.obj').then(r=>{if(!r.ok)throw Error('網格載入失敗');return r.text()}),loadImage('./face_texture.jpg')]);
 parseObj(obj);photo=im;makeFlag();
  const files=await FilesetResolver.forVisionTasks('.');
  detector=await FaceLandmarker.createFromOptions(files,{baseOptions:{modelAssetPath:'./face_landmarker.task',delegate:'CPU'},runningMode:'IMAGE',numFaces:1});
 let ok=detectPhoto();await detector.setOptions({runningMode:'VIDEO'});
  $('exportUV').disabled=!ok;
 status(ok?'照片與模型已載入。':'照片未能自動定位，請使用「手動對齊照片」。');
 return true;
})();
ready.catch(e=>status('模型載入失敗：'+e.message+'。請重新整理網頁。'));
function warp(target, a,b,c, A,B,C){
 const ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1],det=ux*vy-uy*vx;
 if(Math.abs(det)<.001)return;
 const Ux=B[0]-A[0],Uy=B[1]-A[1],Vx=C[0]-A[0],Vy=C[1]-A[1];
 const m0=(Ux*vy-Vx*uy)/det,m1=(Uy*vy-Vy*uy)/det,m2=(Vx*ux-Ux*vx)/det,m3=(Vy*ux-Uy*vx)/det;
 const mx=A[0]-m0*a[0]-m2*a[1],my=A[1]-m1*a[0]-m3*a[1];
 // Slightly expand clipping edges to reduce hairline gaps between triangles.
 let cx=(A[0]+B[0]+C[0])/3,cy=(A[1]+B[1]+C[1])/3;
 const expand=p=>{let dx=p[0]-cx,dy=p[1]-cy,d=Math.hypot(dx,dy)||1;return [p[0]+dx/d*.55,p[1]+dy/d*.55]};
 let q=expand(A),r=expand(B),s=expand(C);
 paint.save();paint.beginPath();paint.moveTo(...q);paint.lineTo(...r);paint.lineTo(...s);paint.closePath();paint.clip();
 paint.transform(m0,m1,m2,m3,mx,my);paint.drawImage(target,0,0);paint.restore();
}
function warpTo(paint,target, a,b,c, A,B,C){
 const ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1],det=ux*vy-uy*vx;
 if(Math.abs(det)<.001)return;
 const Ux=B[0]-A[0],Uy=B[1]-A[1],Vx=C[0]-A[0],Vy=C[1]-A[1];
 const m0=(Ux*vy-Vx*uy)/det,m1=(Uy*vy-Vy*uy)/det,m2=(Vx*ux-Ux*vx)/det,m3=(Vy*ux-Uy*vx)/det;
 const mx=A[0]-m0*a[0]-m2*a[1],my=A[1]-m1*a[0]-m3*a[1];
 // Slightly expand clipping edges to reduce hairline gaps between triangles.
 let cx=(A[0]+B[0]+C[0])/3,cy=(A[1]+B[1]+C[1])/3;
 const expand=p=>{let dx=p[0]-cx,dy=p[1]-cy,d=Math.hypot(dx,dy)||1;return [p[0]+dx/d*.55,p[1]+dy/d*.55]};
 let q=expand(A),r=expand(B),s=expand(C);
 paint.save();paint.beginPath();paint.moveTo(...q);paint.lineTo(...r);paint.lineTo(...s);paint.closePath();paint.clip();
 paint.transform(m0,m1,m2,m3,mx,my);paint.drawImage(target,0,0);paint.restore();
}
function render(points){
 paint.clearRect(0,0,layer.width,layer.height);
 let mode=$('mode').value,src=mode==='flag'?flag:photo,uv=mode==='flag'?flagPoints:photoPoints;
 if(mode==='mesh'){
  paint.strokeStyle='#51f0cf';paint.lineWidth=.8;paint.beginPath();
  for(const [a,b,c] of triangles){paint.moveTo(...points[a]);paint.lineTo(...points[b]);paint.lineTo(...points[c]);paint.closePath()}paint.stroke();
 }else if(uv){
  for(const [a,b,c] of triangles){
   let A=points[a],B=points[b],C=points[c];
   if(Math.abs((B[0]-A[0])*(C[1]-A[1])-(B[1]-A[1])*(C[0]-A[0]))<.2)continue;
   warp(src,uv[a],uv[b],uv[c],A,B,C);
  }
 }
}
function draw(){
 if(!running)return;
 if(video.readyState>=2 && video.currentTime!==lastTime){
  lastTime=video.currentTime;
  try{
   let res=detector.detectForVideo(video,performance.now());
   livePoints=res.faceLandmarks[0]||null;
   let w=view.width,h=view.height;
   ctx.save();if($('mirror').checked){ctx.translate(w,0);ctx.scale(-1,1)}
   ctx.drawImage(video,0,0,w,h);
   if(livePoints){
    let pts=livePoints.map(p=>[p.x*w,p.y*h]);render(pts);
    ctx.globalAlpha=Number($('opacity').value)/100;ctx.drawImage(layer,0,0);
   }
   ctx.restore();$('badge').textContent=livePoints?'追蹤中':'尋找臉部';
  }catch(e){console.error(e);status('追蹤暫時失敗：'+e.message)}
 }
 frame=requestAnimationFrame(draw);
}
$('start').onclick=async()=>{
 $('start').disabled=true;
 try{
    status('正在請求相機權限，請選擇允許。');
  if(!navigator.mediaDevices?.getUserMedia)throw Error('請使用 localhost 或 HTTPS 開啟');
  stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:960},height:{ideal:720}},audio:false});
    video.srcObject=stream;await video.play();status('相機已開啟，正在載入臉部模型。');await ready;
  let scale=Math.min(1,960/video.videoWidth);view.width=layer.width=Math.round(video.videoWidth*scale);view.height=layer.height=Math.round(video.videoHeight*scale);
  running=true;lastTime=-1;$('empty').hidden=true;$('stop').disabled=false;$('shot').disabled=false;
  status('請正面面向攝影機，保持光線充足。');draw();
 }catch(e){stop();status('無法啟動：'+e.message)}
};
function stop(){
 running=false;cancelAnimationFrame(frame);stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;
 $('start').disabled=false;$('stop').disabled=true;$('shot').disabled=true;$('empty').hidden=false;$('badge').textContent='待啟動';
 ctx.clearRect(0,0,view.width,view.height);
}
$('stop').onclick=stop;
$('shot').onclick=()=>{let a=document.createElement('a');a.download='face-mesh.png';a.href=view.toDataURL('image/png');a.click()};
$('opacity').oninput=()=>$('opacityValue').textContent=$('opacity').value+'%';
$('file').onchange=async e=>{
 let f=e.target.files[0];if(!f)return;
 try{
  await ready;let url=URL.createObjectURL(f);let im;try{im=await loadImage(url)}finally{URL.revokeObjectURL(url)}
  photo=im;await detector.setOptions({runningMode:'IMAGE'});let ok;
  try{ok=detectPhoto()}finally{await detector.setOptions({runningMode:'VIDEO'})}
  $('mode').value='portrait';status(ok?'新照片已定位。':'請手動對齊新照片。');
 }catch(err){status('照片載入失敗：'+err.message)}
};
function showCalibration(){
 sc.clearRect(0,0,sourceCanvas.width,sourceCanvas.height);sc.drawImage(photo,0,0,sourceCanvas.width,sourceCanvas.height);
 sc.fillStyle='#00ffd0';clicks.forEach((p,i)=>{sc.beginPath();sc.arc(p[0]*sourceCanvas.width/photo.naturalWidth,p[1]*sourceCanvas.height/photo.naturalHeight,5,0,Math.PI*2);sc.fill();sc.fillText(String(i+1),p[0]*sourceCanvas.width/photo.naturalWidth+7,p[1]*sourceCanvas.height/photo.naturalHeight)});
 $('instruction').textContent='依序點選 '+(clicks.length+1)+' / '+anchors.length+'：'+names[clicks.length];
}
$('calibrate').onclick=async()=>{
 try{await ready;calibrating=true;clicks=[];$('calibration').hidden=false;
 let scale=Math.min(1,900/photo.naturalWidth,900/photo.naturalHeight);sourceCanvas.width=Math.round(photo.naturalWidth*scale);sourceCanvas.height=Math.round(photo.naturalHeight*scale);showCalibration();$('calibration').scrollIntoView({behavior:'smooth'});
 }catch(e){status(e.message)}
};
sourceCanvas.onclick=e=>{
 if(!calibrating)return;let r=sourceCanvas.getBoundingClientRect();clicks.push([(e.clientX-r.left)/r.width*photo.naturalWidth,(e.clientY-r.top)/r.height*photo.naturalHeight]);
 if(clicks.length===anchors.length){try{photoPoints=fit(anchors,clicks);exportUV.disabled=false;$('mode').value='portrait';status('手動對齊完成。')}catch(err){status(err.message)}closeCal()}else showCalibration();
};
function closeCal(){calibrating=false;$('calibration').hidden=true}
$('undo').onclick=()=>{clicks.pop();showCalibration()};$('cancel').onclick=closeCal;
window.addEventListener('beforeunload',()=>stream?.getTracks().forEach(t=>t.stop()));


$('exportUV').onclick=()=>{
 if(!photoPoints)return;
 const out=document.createElement('canvas');out.width=out.height=1024;
 const previous=paint.canvas;
 // Reuse the affine triangle renderer on the output canvas.
 const g=out.getContext('2d');
 g.fillStyle='#b88870';g.fillRect(0,0,1024,1024);
 for(let i=0;i<triangles.length;i++){
  let ids=triangles[i],uvs=uvTriangles[i];
  let src=ids.map(n=>photoPoints[n]);
  let dst=uvs.map(n=>[texcoords[n][0]*1024,(1-texcoords[n][1])*1024]);
  warpTo(g,photo,...src,...dst);
 }
 let a=document.createElement('a');a.download='FaceTexture-ARCore.png';a.href=out.toDataURL('image/png');a.click();
 status('已匯出 ARCore UV 貼圖，可匯入 Unity。');
};



