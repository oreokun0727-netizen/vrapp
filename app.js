
import {
  FilesetResolver,
  HandLandmarker,
  ImageSegmenter
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.getElementById("camera");
const canvas = document.getElementById("screen");
const ctx = canvas.getContext("2d");

const status = document.getElementById("status");
const cursor = document.getElementById("cursor");

let handModel = null;
let segmentModel = null;
let stream = null;

let running = false;
let blurEnabled = true;
let vrEnabled = false;
let lastVideoTime = -1;
let pinchActive = false;
let selectedPanel = null;
let dragOffset = { x: 0, y: 0 };

let lastSegmentTime = 0;
let segmentationBusy = false;

const startButton = document.getElementById("start");
const vrButton = document.getElementById("vr");
const blurButton = document.getElementById("blur");

// カメラ一覧を取得
async function findUltraWideCamera() {
  const devices = await navigator.mediaDevices.enumerateDevices();

  return devices.find(device =>
    /ultra.?wide|超広角|0\.5/i.test(device.label)
  );
}

// カメラ起動
async function startCamera() {
  try {
    startButton.disabled = true;
    status.textContent = "カメラを準備中...";

    // カメラの使用許可を取得
    const permissionStream =
      await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false
      });

    permissionStream.getTracks().forEach(track => track.stop());

    // 超広角カメラを探す
    const ultraWide = await findUltraWideCamera();

    let cameraSettings;

    if (ultraWide) {
      cameraSettings = {
        deviceId: { exact: ultraWide.deviceId },
        width: { ideal: 1280 },
        height: { ideal: 720 }
      };
      status.textContent = "超広角カメラを選択中";
    } else {
      cameraSettings = {
        facingMode: { ideal: "environment" },
        width: { ideal: 1280 },
        height: { ideal: 720 }
      };
      status.textContent = "通常の背面カメラを使用";
    }

    stream = await navigator.mediaDevices.getUserMedia({
      video: cameraSettings,
      audio: false
    });

    video.srcObject = stream;
    await video.play();

    // MediaPipeを読み込む
    status.textContent = "AIを読み込み中...";

    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    // 手の認識
    handModel = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "CPU"
      },
      runningMode: "VIDEO",
      numHands: 1
    });

    // 背景の認識
    try {
      segmentModel = await ImageSegmenter.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
          delegate: "CPU"
        },
        runningMode: "VIDEO",
        outputCategoryMask: true,
        outputConfidenceMasks: false
      });
    } catch (error) {
      console.warn("背景認識を読み込めませんでした", error);
      segmentModel = null;
      blurEnabled = false;
      blurButton.textContent = "背景ぼかし OFF";
    }

    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    canvas.style.opacity = "1";

    running = true;
    startButton.textContent = "カメラ起動中";
    status.textContent = "手をカメラに映してください";

    requestAnimationFrame(mainLoop);

  } catch (error) {
    console.error(error);

    status.textContent = "カメラ起動エラー";
    startButton.disabled = false;
    startButton.textContent = "もう一度起動";

    alert(
      "カメラを起動できませんでした。\n" +
      "Safariのカメラ許可とHTTPSを確認してください。\n\n" +
      error.message
    );
  }
}

// カメラ映像を画面サイズに合わせる
function getCameraSize() {
  const width = canvas.width;
  const height = canvas.height;

  const scale = Math.max(
    width / video.videoWidth,
    height / video.videoHeight
  );

  const drawWidth = video.videoWidth * scale;
  const drawHeight = video.videoHeight * scale;

  return {
    x: (width - drawWidth) / 2,
    y: (height - drawHeight) / 2,
    width: drawWidth,
    height: drawHeight
  };
}

// 背景と人物を合成
function drawCamera(timestamp) {
  if (!video.videoWidth) return;

  const size = getCameraSize();

  // まず背景全体をぼかして描く
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.save();
  ctx.filter = blurEnabled ? "blur(14px)" : "none";

  ctx.drawImage(
    video,
    size.x,
    size.y,
    size.width,
    size.height
  );

  ctx.restore();

  // 背景ぼかしOFFならここで終了
  if (!blurEnabled || !segmentModel || segmentationBusy) {
    return;
  }

  if (timestamp - lastSegmentTime < 100) return;

  lastSegmentTime = timestamp;
  segmentationBusy = true;

  try {
    segmentModel.segmentForVideo(video, timestamp, result => {
      try {
        const mask = result.categoryMask;

        if (!mask) return;

        const maskWidth = mask.width;
        const maskHeight = mask.height;
        const values = mask.getAsUint8Array();

        const maskCanvas = document.createElement("canvas");
        maskCanvas.width = maskWidth;
        maskCanvas.height = maskHeight;

        const maskCtx = maskCanvas.getContext("2d");
        const image = maskCtx.createImageData(
          maskWidth,
          maskHeight
        );

        // 人物部分だけを白くするマスク
        for (let i = 0; i < values.length; i++) {
          const alpha = values[i] === 0 ? 0 : 255;
          const p = i * 4;

          image.data[p] = 255;
          image.data[p + 1] = 255;
          image.data[p + 2] = 255;
          image.data[p + 3] = alpha;
        }

        maskCtx.putImageData(image, 0, 0);

        // 人物だけを別キャンバスに切り抜く
        const personCanvas = document.createElement("canvas");
        personCanvas.width = canvas.width;
        personCanvas.height = canvas.height;

        const personCtx = personCanvas.getContext("2d");

        personCtx.drawImage(
          video,
          size.x,
          size.y,
          size.width,
          size.height
        );

        personCtx.globalCompositeOperation = "destination-in";

        personCtx.drawImage(
          maskCanvas,
          size.x,
          size.y,
          size.width,
          size.height
        );

        personCtx.globalCompositeOperation = "source-over";

        // ぼかした背景の上に人物を重ねる
        ctx.drawImage(personCanvas, 0, 0);

      } catch (error) {
        console.warn("背景合成エラー", error);
      } finally {
        segmentationBusy = false;
      }
    });
  } catch (error) {
    segmentationBusy = false;
    console.warn(error);
  }
}

// 手の位置を画面に表示
function showCursor(x, y, pinching) {
  cursor.style.display = "block";

  cursor.style.left = `${x * window.innerWidth}px`;
  cursor.style.top = `${y * window.innerHeight}px`;

  cursor.classList.toggle("pinching", pinching);
}

// パネルを動かす
function movePanel(x, y, pinching) {
  const px = x * window.innerWidth;
  const py = y * window.innerHeight;

  if (pinching && !pinchActive) {
    const target = document.elementFromPoint(px, py);

    selectedPanel = target?.closest(".window");

    if (selectedPanel) {
      const rect = selectedPanel.getBoundingClientRect();

      dragOffset.x = px - rect.left;
      dragOffset.y = py - rect.top;

      selectedPanel.style.position = "relative";
      selectedPanel.style.zIndex = "10";
    }
  }

  if (pinching && selectedPanel) {
    const rect = selectedPanel.parentElement.getBoundingClientRect();

    const left = px - dragOffset.x - rect.left;
    const top = py - dragOffset.y - rect.top;

    selectedPanel.style.translate = `${left}px ${top}px`;
  }

  if (!pinching && pinchActive) {
    if (selectedPanel) {
      selectedPanel.style.zIndex = "";
    }

    selectedPanel = null;
  }

  pinchActive = pinching;
}

// メイン処理
function mainLoop(timestamp) {
  if (!running) return;

  drawCamera(timestamp);

  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;

    const result = handModel.detectForVideo(
      video,
      timestamp
    );

    if (result.landmarks && result.landmarks.length > 0) {
      const hand = result.landmarks[0];

      const thumb = hand[4];
      const index = hand[8];

      const distance = Math.hypot(
        thumb.x - index.x,
        thumb.y - index.y
      );

      const pinching = distance < 0.055;

      const x = (thumb.x + index.x) / 2;
      const y = (thumb.y + index.y) / 2;

      showCursor(x, y, pinching);
      movePanel(x, y, pinching);

      status.textContent = pinching
        ? "ピンチ操作中"
        : "手を認識しています";

    } else {
      cursor.style.display = "none";
      status.textContent = "手が見つかりません";

      if (pinchActive) {
        movePanel(0, 0, false);
      }
    }
  }

  requestAnimationFrame(mainLoop);
}

// VR表示切り替え
vrButton.addEventListener("click", () => {
  vrEnabled = !vrEnabled;

  document.body.classList.toggle("stereo", vrEnabled);

  vrButton.textContent = vrEnabled
    ? "VR表示 ON"
    : "VR表示 OFF";
});

// 背景ぼかし切り替え
blurButton.addEventListener("click", () => {
  blurEnabled = !blurEnabled;

  blurButton.textContent = blurEnabled
    ? "背景ぼかし ON"
    : "背景ぼかし OFF";
});

// カメラ起動
startButton.addEventListener("click", startCamera);

// ヘルプ画面
document.getElementById("help").addEventListener("click", () => {
  document.getElementById("helpBox").classList.remove("hidden");
});

document.getElementById("closeHelp").addEventListener("click", () => {
  document.getElementById("helpBox").classList.add("hidden");
});

// 画面サイズ変更
window.addEventListener("resize", () => {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
});
