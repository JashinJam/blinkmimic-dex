"use strict";

const $ = id => document.getElementById(id);
const view = $("scene");
const policyPage = document.documentElement.dataset.page === "policy";
const palette = {
  hand_r: [.35, .68, .90], hand_l: [.75, .83, .90],
  object_r: [.99, .63, .24], object_l: [.33, .82, .65],
};
window.wujiClips = Object.create(null);
const meshCache = new Map();
const loading = new Map();
const camera = { yaw: -1.1, tilt: .58, distance: .85, center: [0, 0, 0] };
let clip, track, renderer, running = false, cursor = 0, lastTick = 0, dirty = true;

function decode(text, Type = Float32Array) {
  const raw = atob(text);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Type(bytes.buffer);
}

function trackData(record) {
  if (typeof record.pose !== "string") return record;
  record.pose = record.poseQuantized
    ? Float32Array.from(decode(record.pose, Int16Array), (value, i) => value / (i%12 < 9 ? 32760 : 10000))
    : decode(record.pose);
  for (const key of ["tips", "com", "errors", "proximity"]) {
    if (record[key]) record[key] = decode(record[key]);
  }
  if (record.pressure) record.pressure = decode(record.pressure, Uint8Array);
  return record;
}

function loadClip(id) {
  if (window.wujiClips[id]) return Promise.resolve(window.wujiClips[id]);
  if (!loading.has(id)) {
    loading.set(id, new Promise((resolve, reject) => {
      const node = document.createElement("script");
      node.src = `clips/${id}.js`;
      node.onload = () => resolve(window.wujiClips[id]);
      node.onerror = () => reject(new Error(`无法载入片段 ${id}`));
      document.head.append(node);
    }));
  }
  return loading.get(id);
}

const cross = (a, b) => [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const unit = v => {
  const n = Math.hypot(...v) || 1;
  return v.map(x => x/n);
};
function multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[4*c+r] = a[r]*b[4*c] + a[4+r]*b[4*c+1] + a[8+r]*b[4*c+2] + a[12+r]*b[4*c+3];
    }
  }
  return out;
}
function projection(aspect) {
  const back = [Math.cos(camera.yaw)*Math.cos(camera.tilt), Math.sin(camera.yaw)*Math.cos(camera.tilt), Math.sin(camera.tilt)];
  const right = unit(cross([0, 0, 1], back));
  const up = cross(back, right);
  const eye = camera.center.map((p, i) => p + camera.distance*back[i]);
  const matrix = [right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0,
    -dot(right, eye), -dot(up, eye), -dot(back, eye), 1];
  const f = 1/Math.tan(Math.PI/8);
  return multiply([f/aspect,0,0,0, 0,f,0,0, 0,0,-1.0033,-1, 0,0,-.02003,0], matrix);
}
function modelMatrix(p, i) {
  return new Float32Array([p[i],p[i+3],p[i+6],0, p[i+1],p[i+4],p[i+7],0, p[i+2],p[i+5],p[i+8],0,
    p[i+9],p[i+10],p[i+11],1]);
}

function webglRenderer() {
  const gl = view.getContext("webgl", {antialias: true, alpha: false});
  if (!gl) throw new Error("浏览器无法创建 WebGL 上下文");
  const program = gl.createProgram();
  const vertex = `
    attribute vec3 position, normal;
    uniform mat4 viewProjection, model;
    varying vec3 world, surface;
    void main() {
      world = (model * vec4(position, 1.)).xyz;
      surface = mat3(model) * normal;
      gl_Position = viewProjection * vec4(world, 1.);
    }`;
  const fragment = `
    precision mediump float;
    uniform vec4 paint;
    uniform bool floorMesh;
    varying vec3 world, surface;
    void main() {
      float light = .47 + .53 * abs(dot(normalize(surface), normalize(vec3(.35, -.55, .8))));
      vec3 rgb = paint.rgb * light;
      if (floorMesh) {
        vec2 grid = abs(fract(world.xy / .05 + .5) - .5);
        rgb += vec3(.07) * (1. - smoothstep(.01, .035, min(grid.x, grid.y)));
        rgb *= 1. - .5 * smoothstep(.35, 1.4, length(world.xy));
      }
      gl_FragColor = vec4(rgb, paint.a);
    }`;
  for (const [type, code] of [[gl.VERTEX_SHADER,vertex], [gl.FRAGMENT_SHADER,fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, code);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const location = Object.fromEntries(["viewProjection","model","paint","floorMesh"].map(k => [k, gl.getUniformLocation(program, k)]));
  const pos = gl.getAttribLocation(program, "position"), normal = gl.getAttribLocation(program, "normal");
  gl.enableVertexAttribArray(pos);
  gl.enableVertexAttribArray(normal);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(.067, .102, .166, 1);

  function upload(verts, faces) {
    const n = new Float32Array(verts.length);
    for (let i = 0; i < faces.length; i += 3) {
      const [a,b,c] = [3*faces[i], 3*faces[i+1], 3*faces[i+2]];
      const u = [verts[b]-verts[a], verts[b+1]-verts[a+1], verts[b+2]-verts[a+2]];
      const v = [verts[c]-verts[a], verts[c+1]-verts[a+1], verts[c+2]-verts[a+2]];
      const face = cross(u,v);
      for (const j of [a,b,c]) for (let k = 0; k < 3; k++) n[j+k] += face[k];
    }
    const insert = (target, data) => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(target, buffer);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return buffer;
    };
    return [insert(gl.ARRAY_BUFFER, verts), insert(gl.ARRAY_BUFFER, n),
      insert(gl.ELEMENT_ARRAY_BUFFER, faces), faces.length];
  }
  function mesh(key) {
    if (!meshCache.has(key)) {
      const asset = window.wujiMeshes[key];
      meshCache.set(key, upload(decode(asset.vertices), decode(asset.faces, Uint16Array)));
    }
    return meshCache.get(key);
  }
  const floor = upload(new Float32Array([-1.7,-1.7,0, 1.7,-1.7,0, 1.7,1.7,0, -1.7,1.7,0]),
    new Uint16Array([0,1,2,0,2,3]));
  let draws = 0;
  function draw([vertices, norms, indices, count], matrix, rgb, opacity, isFloor = false) {
    gl.bindBuffer(gl.ARRAY_BUFFER, vertices);
    gl.vertexAttribPointer(pos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, norms);
    gl.vertexAttribPointer(normal, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indices);
    gl.uniformMatrix4fv(location.model, false, matrix);
    gl.uniform4f(location.paint, ...rgb, opacity);
    gl.uniform1i(location.floorMesh, isFloor);
    gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0);
    draws++;
  }
  return {
    render(frame) {
      const px = Math.min(devicePixelRatio || 1, 2);
      const width = Math.round(view.clientWidth*px), height = Math.round(view.clientHeight*px);
      if (view.width !== width || view.height !== height) { view.width = width; view.height = height; }
      gl.viewport(0,0,width,height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      draws = 0;
      gl.uniformMatrix4fv(location.viewProjection, false, projection(width/height));
      draw(floor, new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,clip.floor,1]), [.21,.27,.37], 1, true);
      function renderPose(record, opacity, ghost) {
        const first = Math.min(frame, record.frames-1)*clip.geoms.length*12;
        clip.geoms.forEach(([key, kind], j) => draw(mesh(key), modelMatrix(record.pose, first+j*12),
          ghost ? [.44, .85, 1.] : palette[kind], opacity));
      }
      renderPose(track, 1, false);
      if (policyPage && $("ghost").checked) {
        gl.depthMask(false);
        gl.depthFunc(gl.LEQUAL);
        renderPose(clip.ref, .22, true);
        gl.depthFunc(gl.LESS);
        gl.depthMask(true);
      }
    },
    status() { return {engine: "WebGL", webglError: gl.getError(), draws}; },
  };
}

const number = (value, digits = 1) => Number.isFinite(value) ? value.toFixed(digits) : "—";
function cells(label, right, left, limit = Infinity) {
  return `<tr><td>${label}</td>${[right,left].map(x => `<td${x > limit ? ' class="bad"' : ''}>${number(x)}</td>`).join("")}</tr>`;
}

function metrics(frame) {
  const terminal = $("terminal");
  const stopped = policyPage && !track.completed && frame === track.frames-1;
  terminal.hidden = !stopped;
  if (stopped) {
    const drift = track.termination.object_drift_exceeded;
    terminal.textContent = drift ? `偏离 >20 cm · 第 ${frame} 帧` : `仿真无效 · 第 ${frame} 帧`;
  }
  $("time").textContent = `第 ${frame} / ${track.frames-1} 帧 · ${(frame/50).toFixed(2)} / ${((track.frames-1)/50).toFixed(2)} s`;
  const header = "<table><thead><tr><th>指标</th><th>右侧</th><th>左侧</th></tr></thead><tbody>";
  const com = track.com.subarray(frame*6,frame*6+6);
  const both = clip.mask.every(Boolean);
  const distance = both ? Math.hypot(com[0]-com[3],com[1]-com[4],com[2]-com[5])*100 : NaN;
  let rows = cells("物体质心高度（cm）", clip.mask[0] ? 100*com[2] : NaN, clip.mask[1] ? 100*com[5] : NaN);
  if (policyPage) {
    const e = track.errors.subarray(frame*6,frame*6+6);
    rows += cells("物体位置误差（cm）", clip.mask[0] ? e[0] : NaN, clip.mask[1] ? e[3] : NaN, 3);
    rows += cells("物体朝向误差（°）", clip.mask[0] ? e[1] : NaN, clip.mask[1] ? e[4] : NaN, 30);
    rows += cells("平均指尖误差（cm）", e[2], e[5], 6);
  } else {
    rows += cells("指尖距物体表面约（cm）", track.proximity[frame*2], track.proximity[frame*2+1]);
  }
  $("metrics").innerHTML = header + rows + `</tbody></table><p class="detail">双物体质心间距 ${number(distance)}${both ? " cm" : ""}</p>`;
  const tactile = Boolean(track.pressure);
  $("tactile").hidden = !tactile;
  if (tactile) heatmap(track.pressure, frame);
}

function heatmap(pressure, frame) {
  const canvas = $("heat"), ctx = canvas.getContext("2d");
  const fingers = ["拇", "食", "中", "无名", "小"];
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.font = "14px sans-serif";
  for (let side = 0; side < 2; side++) {
    const left = side*200;
    ctx.fillStyle = "#21374f";
    ctx.fillText(side === 0 ? "右手" : "左手", left+8, 18);
    for (let finger = 0; finger < 5; finger++) {
      const y0 = 25+finger*37;
      const base = frame*240+(side*5+finger)*24;
      ctx.fillStyle = "#21374f";
      ctx.fillText(fingers[finger], left+8, y0+17);
      for (let k = 0; k < 24; k++) {
        const middle = k >= 16;
        const box = middle ? k-16 : k;
        const x = left+48+(middle ? 47 : 0)+(box%4)*8;
        const y = y0+Math.floor(box/4)*8;
        const p = pressure[base+k]/255;
        ctx.fillStyle = p ? `hsl(${205-199*p} 90% ${28+32*p}%)` : "#e5edf5";
        ctx.fillRect(x,y,7,7);
      }
    }
  }
}

function home() {
  if (!clip) return;
  const distance = Math.max(.38, Math.min(1.5, clip.radius*2.9));
  Object.assign(camera, { center:[...clip.center], yaw:-1.1, tilt:.58, distance });
  dirty = true;
}
function assignTrack() {
  track = trackData(policyPage ? clip.policies[$("policy").value] : clip.ref);
  $("frame").max = track.frames-1;
  cursor = Math.min(cursor, track.frames-1);
  $("frame").value = Math.floor(cursor);
  $("source").textContent = policyPage ? track.label : "原始参考 · 50 Hz";
  dirty = true;
}
function displayError(error) {
  $("error").hidden = false;
  $("error").textContent = error.message;
  console.error(error);
}
async function selectClip() {
  const id = $("clip").value;
  try {
    const next = await loadClip(id);
    if ($("clip").value !== id) return;
    clip = next;
    trackData(clip.ref);
    cursor = 0;
    assignTrack();
    home();
    document.documentElement.dataset.ready = "true";
  } catch (error) { displayError(error); }
}
function clipOptions() {
  const task = $("task").value;
  const records = window.wujiIndex.filter(x => (!policyPage || x.compare) && (!task || task === x.task));
  $("clip").replaceChildren(...records.map(x => new Option(x.id, x.id)));
  return selectClip();
}
function showFrame(frame) {
  if (!track) return;
  cursor = Math.max(0,Math.min(track.frames-1,frame));
  $("frame").value = Math.floor(cursor);
  dirty = true;
}
function togglePlay() {
  if (!track) return;
  running = !running;
  if (running && cursor >= track.frames-1) showFrame(0);
  $("play").textContent = running ? "暂停" : "播放";
}
function tick(now) {
  try {
    if (running && track) {
      showFrame(cursor + Math.min(now-lastTick,100)*.05*Number($("rate").value));
      if (cursor >= track.frames-1) togglePlay();
    }
    if (dirty && track) {
      const frame = Math.floor(cursor);
      renderer.render(frame);
      metrics(frame);
      dirty = false;
    }
    lastTick = now;
    requestAnimationFrame(tick);
  } catch (error) { displayError(error); }
}

$("task").addEventListener("change", clipOptions);
$("clip").addEventListener("change", selectClip);
$("policy").addEventListener("change", () => { if (clip) assignTrack(); });
$("ghost").addEventListener("change", () => { dirty = true; });
$("play").addEventListener("click", togglePlay);
$("prev").addEventListener("click", () => showFrame(Math.floor(cursor)-1));
$("next").addEventListener("click", () => showFrame(Math.floor(cursor)+1));
$("frame").addEventListener("input", () => showFrame(Number($("frame").value)));
$("home").addEventListener("click", home);
new ResizeObserver(() => { dirty = true; }).observe(view);
view.addEventListener("contextmenu", e => e.preventDefault());
view.addEventListener("pointerdown", e => view.setPointerCapture(e.pointerId));
view.addEventListener("pointermove", e => {
  if (!e.buttons) return;
  if ((e.buttons & 2) || e.shiftKey) {
    const k = camera.distance*.0018;
    camera.center[0] += Math.sin(camera.yaw)*e.movementX*k;
    camera.center[1] -= Math.cos(camera.yaw)*e.movementX*k;
    camera.center[2] += e.movementY*k;
  } else {
    camera.yaw -= e.movementX*.008;
    camera.tilt = Math.max(-.08, Math.min(1.52, camera.tilt+e.movementY*.008));
  }
  dirty = true;
});
view.addEventListener("wheel", e => {
  e.preventDefault();
  camera.distance = Math.max(.16,Math.min(3,camera.distance*Math.exp(e.deltaY*.001)));
  dirty = true;
}, {passive:false});
window.wujiStatus = () => ({clip:clip?.id, frame:Math.floor(cursor), frames:track?.frames, camera:[...camera.center,camera.yaw,camera.tilt,camera.distance],
  ...(renderer?.status() || {})});
try {
  renderer = webglRenderer();
  clipOptions();
  requestAnimationFrame(tick);
} catch (error) { displayError(error); }
