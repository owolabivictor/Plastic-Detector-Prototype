// Loads a script from the first host that works (jsDelivr, then unpkg as backup)
function loadScript(urls) {
  return new Promise((resolve, reject) => {
    let i = 0;
    (function next() {
      if (i >= urls.length) return reject(new Error("blocked or offline"));
      const s = document.createElement("script");
      s.src = urls[i++];
      s.onload = resolve;
      s.onerror = () => {
        s.remove();
        next();
      };
      document.head.appendChild(s);
    })();
  });
}
const libsReady = (async () => {
  await loadScript([
    "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
    "https://unpkg.com/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
  ]);
  await loadScript([
    "https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js",
    "https://unpkg.com/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js",
  ]);
})();

const $ = (id) => document.getElementById(id);
const video = $("video"),
  canvas = $("overlay"),
  ctx = canvas.getContext("2d");

let model = null,
  running = false,
  stream = null,
  audio = null,
  watchId = null;
let total = 0,
  stable = 0,
  up = 0,
  down = 0; // counting state
let events = [],
  here = null; // log of counted bottles, last GPS position
let startTime = 0,
  lastFrame = 0,
  fps = 0,
  fpsSum = 0,
  fpsN = 0;

const setMsg = (t) => {
  $("msg").textContent = t;
  $("msg").hidden = !t;
};

// ---- 1. Start: load model, open camera, begin loop ----
async function start() {
  $("startBtn").disabled = true;
  audio = audio || new (window.AudioContext || window.webkitAudioContext)(); // must be created on a click
  setMsg("Loading detection model...");
  try {
    await libsReady;
  } catch (e) {
    setMsg(
      "Step 1 failed: the AI libraries could not be downloaded (" +
        e.message +
        "). Try another network, such as a phone hotspot, then reload.",
    );
    $("startBtn").disabled = false;
    return;
  }
  try {
    await tf.ready(); // starts the engine (WebGL or CPU)
    model = model || (await cocoSsd.load({ base: "lite_mobilenet_v2" })); // the lightest, fastest version
  } catch (e) {
    console.error(e);
    setMsg(
      "Step 2 failed: the model could not be loaded (" +
        e.message +
        "). Try another network or browser, then reload.",
    );
    $("startBtn").disabled = false;
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "environment",
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });
  } catch (e) {
    setMsg(
      "Camera is blocked. Allow camera access in the browser and try again.",
    );
    $("startBtn").disabled = false;
    return;
  }
  video.srcObject = stream;
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  if (navigator.geolocation)
    // optional: tag detections with location
    watchId = navigator.geolocation.watchPosition(
      (p) => (here = { lat: p.coords.latitude, lon: p.coords.longitude }),
      () => {},
    );
  total = stable = up = down = 0;
  events = [];
  fpsSum = fpsN = 0;
  $("totalCount").textContent = 0;
  $("report").textContent = "";
  $("reportHead").hidden = true;
  renderLog();
  startTime = Date.now();
  running = true;
  lastFrame = performance.now();
  setMsg("");
  $("stopBtn").disabled = false;
  loop();
}

// ---- 2. The real-time loop: every frame is checked as it arrives ----
async function loop() {
  if (!running) return;
  const predictions = await model.detect(video); // find objects in this frame
  const bottles = predictions.filter(
    (p) => p.class === "bottle" && p.score >= 0.5,
  );
  draw(bottles);
  updateCount(bottles.length);
  const now = performance.now(); // measure speed
  fps = 0.85 * fps + 0.15 * (1000 / (now - lastFrame));
  lastFrame = now;
  fpsSum += fps;
  fpsN++;
  $("fps").textContent = fps.toFixed(0);
  requestAnimationFrame(loop);
}

// ---- 3. Feedback: red box and label on the live screen ----
function draw(bottles) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 4;
  ctx.font = "bold 20px system-ui, sans-serif";
  for (const b of bottles) {
    const [x, y, w, h] = b.bbox;
    ctx.strokeStyle = "#D6322D";
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = "#D6322D";
    ctx.fillRect(x, Math.max(y - 28, 0), 78, 28);
    ctx.fillStyle = "#fff";
    ctx.fillText("Bottle", x + 8, Math.max(y - 7, 21));
  }
}

// ---- 4. Counting: a bottle is counted only if it stays in view for 4 checks (ignores flicker) ----
function updateCount(n) {
  $("nowCount").textContent = n;
  if (n > stable) {
    up++;
    down = 0;
    if (up >= 4) {
      addCount(n - stable);
      stable = n;
      up = 0;
    }
  } else if (n < stable) {
    down++;
    up = 0;
    if (down >= 6) {
      stable = n;
      down = 0;
    }
  } // bottle left the view
  else {
    up = down = 0;
  }
}
function addCount(k) {
  total += k;
  $("totalCount").textContent = total;
  events.push({ time: new Date(), k, pos: here });
  if ($("soundOn").checked) beep();
  renderLog();
}
function beep() {
  const o = audio.createOscillator(),
    g = audio.createGain();
  o.frequency.value = 880;
  g.gain.value = 0.15;
  o.connect(g);
  g.connect(audio.destination);
  o.start();
  o.stop(audio.currentTime + 0.12);
}
const place = (p) =>
  p ? `${p.lat.toFixed(4)}, ${p.lon.toFixed(4)}` : "location off";
function renderLog() {
  const last = events.slice(-5).reverse();
  $("log").innerHTML = last.length
    ? last
        .map(
          (e) =>
            `<li>${e.time.toLocaleTimeString()}: +${e.k} bottle (${place(e.pos)})</li>`,
        )
        .join("")
    : "<li>Nothing yet</li>";
}

// ---- 5. End of shift: stop the camera and show the report ----
function stop() {
  running = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (watchId !== null) navigator.geolocation.clearWatch(watchId);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const mins = ((Date.now() - startTime) / 60000).toFixed(1);
  const located = events.filter((e) => e.pos);
  $("reportHead").hidden = false;
  $("report").textContent =
    `Shift length: ${mins} min\nBottles counted: ${total}\nAverage speed: ${fpsN ? (fpsSum / fpsN).toFixed(0) : 0} frames per second\n` +
    (located.length
      ? `First detection location: ${place(located[0].pos)}`
      : "Locations: not available (location was off)");
  setMsg("Shift ended. Press Start camera for a new shift.");
  $("startBtn").disabled = false;
  $("stopBtn").disabled = true;
}

$("startBtn").addEventListener("click", start);
$("stopBtn").addEventListener("click", stop);
