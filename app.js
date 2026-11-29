import { FilesetResolver, HandLandmarker, ImageSegmenter } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const $ = id => document.getElementById(id);
const video = $("camera"), view = $("passthrough"), ctx = view.getContext("2d");
const statusEl = $("status"), cursor = $("handCursor");
let stream=null, handLandmarker=null, segmenter=null, running=false, stereo=false, blurOn=true;
let lastVideoTime=-1, pinchWasDown=false, dragging=null, selectedCameraId=null;
let rafId=null, lastSegmentation=0;

function setStatus(s){statusEl.textContent=s;}

async function getCameraDevices(){
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices.filter(d=>d.kind==="videoinput");
}
function isUltraWideLabel(label){
  return /ultra.?wide|超広角|0\.5|back ultra/i.test(label);
}
async function startCamera(){
  if(!navigator.mediaDevices?.getUserMedia){alert("SafariのHTTPSページで開いてください。");return;}
  $("startBtn").disabled=true; setStatus("カメラを探しています…");
  try{
    // First request permission, then enumerate named cameras. iOS may expose only one camera.
    let first = await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:"environment"}}});
    first.getTracks().forEach(t=>t.stop());
    const devices=await getCameraDevices();
    const ultra=devices.find(d=>isUltraWideLabel(d.label));
    selectedCameraId=ultra?.deviceId || null;
    const videoConstraint=selectedCameraId
      ? {deviceId:{exact:selectedCameraId},width:{ideal:1280},height:{ideal:720}}
      : {facingMode:{ideal:"environment"},width:{ideal:1280},height:{ideal:720}};
    stream=await navigator.mediaDevices.getUserMedia({audio:false,video:videoConstraint});
    video.srcObject=stream; await video.play();
    setStatus(selectedCameraId?"超広角カメラを起動中":"背面カメラを起動中（超広角は未公開）");
    const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    handLandmarker=await HandLandmarker.createFromOptions(vision,{
      baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",delegate:"CPU"},
      runningMode:"VIDEO",numHands:1
    });
    try{
      segmenter=await ImageSegmenter.createFromOptions(vision,{
        baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",delegate:"CPU"},
        runningMode:"VIDEO",outputCategoryMask:true,outputConfidenceMasks:false
      });
    }catch(e){console.warn("背景ぼかしモデルを読み込めませんでした",e);segmenter=null;blurOn=false;$("blurBtn").textContent="背景ぼかし OFF";}
    running=true; $("startBtn").textContent="カメラ起動中"; setStatus("手をカメラに映してください");
    resizeCanvas(); window.addEventListener("resize",resizeCanvas); rafId=requestAnimationFrame(loop);
  }catch(err){
    console.error(err); setStatus("起動できませんでした"); $("startBtn").disabled=false; $("startBtn").textContent="もう一度試す";
    alert("カメラを起動できませんでした。Safariのカメラ許可とHTTPSを確認してください。\n"+(err.message||err));
  }
}
function resizeCanvas(){const dpr=Math.min(devicePixelRatio||1,1.5);view.width=Math.round(innerWidth*dpr);view.height=Math.round(innerHeight*dpr);}
function drawCamera(timestamp){
  if(!video.videoWidth)return;
  const w=view.width,h=view.height;
  // Fill canvas like a cover crop.
  const scale=Math.max(w/video.videoWidth,h/video.videoHeight);
  const dw=video.videoWidth*scale,dh=video.videoHeight*scale,dx=(w-dw)/2,dy=(h-dh)/2;
  ctx.save();ctx.clearRect(0,0,w,h);
  if(blurOn && segmenter && timestamp-lastSegmentation>100){
    lastSegmentation=timestamp;
    try{
      segmenter.segmentForVideo(video,timestamp,result=>{
        const mask=result.categoryMask;
        if(!mask){drawFallback(dx,dy,dw,dh,w,h);return;}
        const mw=mask.width,mh=mask.height,arr=mask.getAsUint8Array();
        const maskCanvas=document.createElement("canvas");maskCanvas.width=mw;maskCanvas.height=mh;
        const mctx=maskCanvas.getContext("2d"),im=mctx.createImageData(mw,mh);
        for(let i=0;i<arr.length;i++){const v=arr[i]===0?0:255;const p=i*4;im.data[p]=255;im.data[p+1]=255;im.data[p+2]=255;im.data[p+3]=v;}
        mctx.putImageData(im,0,0);
        ctx.save();ctx.filter="blur(13px)";ctx.drawImage(video,dx,dy,dw,dh);ctx.filter="none";
        ctx.globalCompositeOperation="destination-in";ctx.drawImage(maskCanvas,dx,dy,dw,dh);ctx.restore();
        ctx.save();ctx.filter="blur(13px)";ctx.globalAlpha=.92;ctx.drawImage(video,dx,dy,dw,dh);ctx.restore();
        ctx.save();ctx.globalCompositeOperation="source-over";ctx.drawImage(maskCanvas,dx,dy,dw,dh);ctx.globalCompositeOperation="source-in";ctx.filter="none";ctx.drawImage(video,dx,dy,dw,dh);ctx.restore();
        ctx.fillStyle="#07102055";ctx.fillRect(0,0,w,h);
      });
    }catch(e){drawFallback(dx,dy,dw,dh,w,h);}
  }else{drawFallback(dx,dy,dw,dh,w,h);}
  ctx.restore();
}
function drawFallback(dx,dy,dw,dh,w,h){ctx.save();ctx.filter=blurOn?"blur(13px)":"none";ctx.drawImage(video,dx,dy,dw,dh);ctx.restore();ctx.fillStyle="#07102055";ctx.fillRect(0,0,w,h);}
function loop(now){
  if(!running)return;
  drawCamera(now);
  if(video.currentTime!==lastVideoTime){
    lastVideoTime=video.currentTime;
    const result=handLandmarker.detectForVideo(video,now);
    if(result.landmarks?.length){
      const lm=result.landmarks[0],thumb=lm[4],index=lm[8];
      const x=(thumb.x+index.x)/2,y=(thumb.y+index.y)/2;
      const pinch=Math.hypot(thumb.x-index.x,thumb.y-index.y)<.065;
      updateCursor(x,y,pinch);handlePinch(x,y,pinch);
      setStatus(pinch?"ピンチ検出中":"手を認識中");
    }else{cursor.style.display="none";pinchWasDown=false;dragging=null;setStatus("手が見つかりません");}
  }
  rafId=requestAnimationFrame(loop);
}
function updateCursor(x,y,pinch){
  const rect=$("stage").getBoundingClientRect();cursor.style.display="block";
  cursor.style.left=`${rect.left+(1-x)*rect.width}px`;cursor.style.top=`${rect.top+y*rect.height}px`;
  cursor.classList.toggle("pinching",pinch);
}
function handlePinch(x,y,pinch){
  const px=(1-x)*innerWidth,py=y*innerHeight;
  if(pinch&&!pinchWasDown){
    const target=document.elementFromPoint(px,py)?.closest(".panel");
    if(target)dragging={el:target,startX:px,startY:py};
  }
  if(pinch&&dragging){dragging.el.style.translate=`${px-dragging.startX}px ${py-dragging.startY}px`;}
  if(!pinch&&pinchWasDown){dragging=null;}
  pinchWasDown=pinch;
}
function toggleStereo(){stereo=!stereo;document.body.classList.toggle("stereo",stereo);$("vrBtn").textContent=stereo?"VR表示 ON":"VR表示 OFF";}
function toggleBlur(){blurOn=!blurOn;$("blurBtn").textContent=blurOn?"背景ぼかし ON":"背景ぼかし OFF";}
$("startBtn").addEventListener("click",startCamera);
$("vrBtn").addEventListener("click",toggleStereo);
$("blurBtn").addEventListener("click",toggleBlur);
$("helpBtn").addEventListener("click",()=>$("modal").classList.remove("hidden"));
$("settingsBtn").addEventListener("click",()=>$("modal").classList.remove("hidden"));
$("closeModal").addEventListener("click",()=>$("modal").classList.add("hidden"));
$("modal").addEventListener("click",e=>{if(e.target===$("modal"))$("modal").classList.add("hidden");});
document.addEventListener("visibilitychange",()=>{if(document.hidden&&stream)stream.getTracks().forEach(t=>t.stop());});
