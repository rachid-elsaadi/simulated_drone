"""Build results/viewer.html: an interactive 3D flight viewer (three.js) of every mission.

Includes the Sprint 1 missions and, if run_sprint2.py has been run, the Sprint 2 path
library with the passive-radar view (receiver, transmitter direction, live Doppler chart).

Run after run_sprint1.py / run_sprint2.py:
    python make_viewer.py            build results/viewer.html and open it in your browser
    python make_viewer.py --no-open  build only
    python make_viewer.py --open     just open the existing viewer (no rebuild)

The 3D library (three.js, MIT licence, in vendor/) is embedded in the page, so it works offline.
"""
import csv
import json
import sys
import webbrowser
from pathlib import Path
import numpy as np

from drone_sim import SPRINT1_MISSIONS
from drone_sim.paths import PATH_LIBRARY
from drone_sim.radar import PassiveRadarConfig

RES = Path(__file__).parent / "results"
S2 = RES / "sprint2"
VENDOR = Path(__file__).parent / "vendor"
FPS = 20  # replay sample rate


def _read_csv(path):
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        data = np.array([[float(x) if x != "" else np.nan for x in row] for row in r])
    return {n: i for i, n in enumerate(head)}, data


def load_radar(path):
    col, d = _read_csv(path)
    c = lambda n: d[:, col[n]]
    status = np.where(c("airborne") < 0.5, 0, np.where(c("detected") > 0.5, 1, np.where(c("in_clutter") > 0.5, 3, 2)))
    mfd = [None if np.isnan(x) else round(float(x), 2) for x in c("meas_doppler_hz")]
    return {"rt": np.round(c("t"), 3).tolist(), "rb": np.round(c("bistatic_range_m"), 1).tolist(),
            "fd": np.round(c("doppler_hz"), 2).tolist(), "snr": np.round(c("snr_db"), 1).tolist(),
            "pd": np.round(c("pd"), 3).tolist(), "st": status.astype(int).tolist(), "mfd": mfd,
            "rr": np.round(c("rx_range_m"), 1).tolist()}


def load(path):
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        data = np.array([[float(x) for x in row] for row in r])
    col = {n: i for i, n in enumerate(head)}
    step = max(1, int(round(1 / (FPS * (data[1, 0] - data[0, 0])))))
    d = data[::step]
    g = lambda *names: d[:, [col[n] for n in names]]
    return {
        "t": np.round(d[:, col["t"]], 3).tolist(),
        "p": np.round(g("pos_x", "pos_y", "pos_z"), 3).tolist(),
        "v": np.round(g("vel_x", "vel_y", "vel_z"), 3).tolist(),
        "e": np.round(g("roll", "pitch", "yaw"), 4).tolist(),
        "r": np.round(g("ref_x", "ref_y", "ref_z"), 3).tolist(),
        "m": np.round(g("motor1", "motor2", "motor3", "motor4"), 2).tolist(),
        "w": np.round(g("wind_x", "wind_y", "wind_z"), 2).tolist(),
        "s": d[:, col["segment"]].astype(int).tolist(),
    }


def main():
    missions = {}
    for name, fn in PATH_LIBRARY.items():
        if not (S2 / f"{name}_flight.csv").exists():
            continue
        m = fn()
        missions[name] = {"group": "Sprint 2 · flight paths + radar", "desc": m.description,
                          "labels": m.build().labels, **load(S2 / f"{name}_flight.csv")}
        if (S2 / f"{name}_radar.csv").exists():
            missions[name]["radar"] = load_radar(S2 / f"{name}_radar.csv")
    for name, fn in SPRINT1_MISSIONS.items():
        for wind in (False, True):
            tag = name + ("_wind" if wind else "")
            if not (RES / f"{tag}_log.csv").exists():
                continue
            m = fn()
            labels = m.build().labels
            desc = m.description + ("  Wind 3.2 m/s + 1.5 m/s gusts." if wind else "")
            missions[tag] = {"group": "Sprint 1 · missions", "desc": desc, "labels": labels,
                             **load(RES / f"{tag}_log.csv")}
    S3 = RES / "sprint3"
    for key, label in [("pid", "PID"), ("pid_observer", "PID + observer"), ("pid_observer_ai", "PID + observer + AI")]:
        f = S3 / f"figure_eight_windy_{key}_flight.csv"
        if f.exists():
            m = PATH_LIBRARY["figure_eight"]()
            missions[f"s3_figure_eight_windy_{key}"] = {
                "group": "Sprint 3 · controller comparison", "title": f"figure-eight in wind: {label}",
                "desc": f"{label} — figure-eight with 4 m/s wind + gusts, +0.15 kg payload, 10% battery sag.",
                "labels": m.build().labels, **load(f)}
    rc = PassiveRadarConfig()
    radar = {"tx": rc.tx_pos, "rx": rc.rx_pos, "notch": rc.clutter_notch_hz, "name": rc.name,
             "mhz": rc.freq_hz / 1e6, "baseline": rc.baseline}
    js = lambda name: json.dumps((VENDOR / name).read_text(encoding="utf-8")).replace("</", "<\\/")
    html = TEMPLATE.replace("__THREE_SRC__", js("three.module.min.js")) \
                   .replace("__ORBIT_SRC__", js("OrbitControls.js")) \
                   .replace("__DATA__", json.dumps(missions, separators=(",", ":"))) \
                   .replace("__RADAR__", json.dumps(radar))
    (RES / "viewer.html").write_text(html, encoding="utf-8")
    print(f"Wrote {RES / 'viewer.html'}  ({len(missions)} missions)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Simulated Drone — 3D Flight Viewer</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  :root{--bg:#0f1720;--panel:rgba(15,23,32,.82);--fg:#e8eef4;--mut:#8fa3b8;--acc:#4da3ff;--line:rgba(255,255,255,.1)}
  *{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:13px/1.4 system-ui,Segoe UI,sans-serif;overflow:hidden}
  #c{position:fixed;inset:0}
  .panel{position:fixed;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;backdrop-filter:blur(6px)}
  #top{top:12px;left:12px;right:12px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
  #top h1{font-size:15px;margin:0 8px 0 0;font-weight:600}
  select,button{background:#1c2733;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 10px;font:inherit;cursor:pointer}
  button.on{background:var(--acc);color:#04121f;border-color:var(--acc)}
  #desc{color:var(--mut);flex:1;min-width:200px}
  #hud{top:72px;right:12px;width:250px;font-variant-numeric:tabular-nums}
  #hud .row{display:flex;justify-content:space-between;padding:2px 0}#hud .k{color:var(--mut)}
  #hud h3{margin:10px 0 4px;font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut)}
  .bar{height:8px;background:#1c2733;border-radius:4px;overflow:hidden;margin:3px 0 6px}.bar i{display:block;height:100%;background:var(--acc)}
  #state{font-weight:700;font-size:15px}
  #bottom{left:12px;right:12px;bottom:12px;display:flex;gap:12px;align-items:center}
  #bottom input[type=range]{flex:1;accent-color:var(--acc)}
  #time{font-variant-numeric:tabular-nums;min-width:110px;text-align:right}
  #help{left:12px;top:72px;color:var(--mut);font-size:12px;max-width:230px}
  #radar{left:12px;bottom:76px;width:430px;font-variant-numeric:tabular-nums;display:none}
  #radar .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:4px 10px;margin:6px 0 8px}
  #radar .k{color:var(--mut);font-size:11px}#radar .v{font-size:14px;font-weight:600}
  #rstat{font-weight:700;padding:2px 8px;border-radius:5px;font-size:12px}
  #strip{width:100%;height:130px;display:block;background:#0b1118;border-radius:6px}
  #err{position:fixed;inset:0;display:none;align-items:center;justify-content:center;text-align:center;padding:40px;font-size:15px}
</style></head><body>
<canvas id="c"></canvas>
<div id="top" class="panel">
  <h1>🛩 Simulated Drone</h1>
  <select id="mission"></select>
  <span id="desc"></span>
  <button id="follow">Follow cam</button>
  <button id="fpv">Chase view</button>
</div>
<div id="help" class="panel">
  <b style="color:var(--fg)">Controls</b><br>
  Drag to orbit · scroll to zoom · right-drag to pan<br>
  Space play/pause · ←/→ seek · 1–5 speed<br><br>
  <span style="color:#ff5a5a">■</span> front motors &nbsp;<span style="color:#4da3ff">■</span> rear motors<br>
  <span style="color:#aab">- -</span> planned path &nbsp;<span style="color:#ffb347">━</span> flown trail<br>
  <span style="color:#7ee787">➜</span> wind<br>
  <span style="color:#ffd166">▲</span> radar receiver &nbsp;<span style="color:#ff9f43">- -</span> to TV transmitter<br>
  <span style="color:#3ddc84">━</span>/<span style="color:#ff5a5a">━</span> echo detected / missed
</div>
<div id="hud" class="panel">
  <div class="row"><span id="state">—</span><span id="phase" class="k"></span></div>
  <h3>Flight</h3>
  <div class="row"><span class="k">Altitude</span><span id="alt"></span></div>
  <div class="row"><span class="k">Speed</span><span id="spd"></span></div>
  <div class="row"><span class="k">Climb rate</span><span id="vz"></span></div>
  <div class="row"><span class="k">Position E/N</span><span id="pos"></span></div>
  <div class="row"><span class="k">Path error</span><span id="perr"></span></div>
  <h3>Attitude</h3>
  <div class="row"><span class="k">Roll</span><span id="roll"></span></div>
  <div class="row"><span class="k">Pitch</span><span id="pitch"></span></div>
  <div class="row"><span class="k">Heading</span><span id="yaw"></span></div>
  <h3>Motor thrust (max 6 N)</h3>
  <div id="motors"></div>
  <h3>Environment</h3>
  <div class="row"><span class="k">Wind</span><span id="wind"></span></div>
</div>
<div id="radar" class="panel">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <b id="rname">Passive radar</b><span id="rstat">—</span></div>
  <div class="grid">
    <div><div class="k">Bistatic range</div><div class="v" id="rb"></div></div>
    <div><div class="k">Doppler</div><div class="v" id="rfd"></div></div>
    <div><div class="k">SNR</div><div class="v" id="rsnr"></div></div>
    <div><div class="k">Pd</div><div class="v" id="rpd"></div></div>
  </div>
  <canvas id="strip" width="800" height="260"></canvas>
</div>
<div id="bottom" class="panel">
  <button id="play" class="on">❚❚ Pause</button>
  <select id="speed"><option>0.5</option><option selected>1</option><option>2</option><option>4</option><option>8</option></select>
  <input id="scrub" type="range" min="0" max="1000" value="0">
  <span id="time"></span>
</div>
<div id="err">The 3D view could not start in this browser. Please open this file in an up-to-date Chrome, Edge or Firefox.</div>

<script>
// three.js r160 (MIT licence) is embedded below so the viewer works offline, straight from disk.
(function () {
  const mod = src => URL.createObjectURL(new Blob([src], {type: 'text/javascript'}));
  const map = document.createElement('script');
  map.type = 'importmap';
  map.textContent = JSON.stringify({imports: {
    'three': mod(__THREE_SRC__),
    'three/addons/controls/OrbitControls.js': mod(__ORBIT_SRC__)
  }});
  document.currentScript.after(map);
})();
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
const DATA = __DATA__;
const RADAR = __RADAR__;
const $ = id => document.getElementById(id);

// sim frame (x east, y north, z up)  ->  three.js (x, y up, z = -north)
const V = (p) => new THREE.Vector3(p[0], p[2], -p[1]);

const renderer = new THREE.WebGLRenderer({canvas:$('c'), antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x9cc3e6);
scene.fog = new THREE.Fog(0x9cc3e6, 120, 400);
const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 12000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

scene.add(new THREE.HemisphereLight(0xffffff, 0x445533, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(40, 80, 30); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, {left:-120, right:120, top:120, bottom:-120, far:300});
scene.add(sun, sun.target);

const ground = new THREE.Mesh(new THREE.PlaneGeometry(40000, 40000), new THREE.MeshLambertMaterial({color:0x6b8f4e}));
ground.rotation.x = -Math.PI/2; ground.receiveShadow = true; scene.add(ground);
const grid = new THREE.GridHelper(4000, 400, 0x2f4a22, 0x557a3f); grid.position.y = 0.02; scene.add(grid);
// take-off pad
const pad = new THREE.Mesh(new THREE.CircleGeometry(1.2, 32), new THREE.MeshLambertMaterial({color:0x333a40}));
pad.rotation.x = -Math.PI/2; pad.position.y = 0.03; scene.add(pad);
const padH = new THREE.Mesh(new THREE.RingGeometry(0.8, 0.95, 32), new THREE.MeshBasicMaterial({color:0xffcc33}));
padH.rotation.x = -Math.PI/2; padH.position.y = 0.04; scene.add(padH);
// north arrow / axes
const axes = new THREE.AxesHelper(3); axes.position.set(0, 0.05, 0); scene.add(axes);

// ---------- drone model (real size ~0.5 m, drawn 4x larger so it is visible from afar) ----------
const drone = new THREE.Group(); scene.add(drone);
const S = 4.0;
const matBody = new THREE.MeshStandardMaterial({color:0x22272e, roughness:.5, metalness:.3});
const matArm = new THREE.MeshStandardMaterial({color:0x3b434d, roughness:.6});
const body = new THREE.Mesh(new THREE.BoxGeometry(0.18*S, 0.07*S, 0.12*S), matBody); body.castShadow = true; drone.add(body);
const canopy = new THREE.Mesh(new THREE.SphereGeometry(0.06*S, 16, 12, 0, Math.PI*2, 0, Math.PI/2), new THREE.MeshStandardMaterial({color:0xd8dde3, roughness:.3}));
canopy.position.y = 0.035*S; drone.add(canopy);
const cam = new THREE.Mesh(new THREE.BoxGeometry(0.04*S,0.04*S,0.05*S), matBody); cam.position.set(0.1*S,-0.04*S,0); drone.add(cam);
const props = [];
const motorAng = [45, 135, 225, 315].map(a => a*Math.PI/180);
motorAng.forEach((a, i) => {
  const L = 0.2*S, mx = Math.cos(a)*L, mz = -Math.sin(a)*L;     // body x fwd, y left -> three (x, -z)
  const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.008*S, 0.008*S, L), matArm);
  arm.rotation.z = Math.PI/2; arm.rotation.y = a;
  arm.position.set(mx/2, 0, mz/2); arm.castShadow = true; drone.add(arm);
  const front = i === 0 || i === 3;
  const motor = new THREE.Mesh(new THREE.CylinderGeometry(0.022*S, 0.022*S, 0.03*S, 16), new THREE.MeshStandardMaterial({color: front?0xc0392b:0x2471a3}));
  motor.position.set(mx, 0.015*S, mz); motor.castShadow = true; drone.add(motor);
  const prop = new THREE.Group(); prop.position.set(mx, 0.035*S, mz);
  const blade = new THREE.Mesh(new THREE.BoxGeometry(0.2*S, 0.003*S, 0.018*S), new THREE.MeshStandardMaterial({color:0x111111}));
  prop.add(blade);
  const disc = new THREE.Mesh(new THREE.CircleGeometry(0.1*S, 24), new THREE.MeshBasicMaterial({color: front?0xff5a5a:0x4da3ff, transparent:true, opacity:.18, side:THREE.DoubleSide}));
  disc.rotation.x = -Math.PI/2; prop.add(disc);
  prop.userData = {dir: i % 2 ? 1 : -1, disc};
  drone.add(prop); props.push(prop);
});
// blinking LED
const led = new THREE.Mesh(new THREE.SphereGeometry(0.012*S), new THREE.MeshBasicMaterial({color:0x33ff66}));
led.position.set(-0.09*S, 0.02*S, 0); drone.add(led);
drone.traverse(o => { if (o.isMesh) o.castShadow = true; });
drone.rotation.order = 'YZX';

// wind arrow
const windArrow = new THREE.ArrowHelper(new THREE.Vector3(1,0,0), new THREE.Vector3(), 1, 0x7ee787, 0.6, 0.35);
scene.add(windArrow);
// vertical drop line to ground
const dropGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
const drop = new THREE.Line(dropGeo, new THREE.LineDashedMaterial({color:0xffffff, dashSize:.3, gapSize:.3, transparent:true, opacity:.5}));
scene.add(drop);
const target = new THREE.Mesh(new THREE.SphereGeometry(0.12), new THREE.MeshBasicMaterial({color:0xffb347, transparent:true, opacity:.6}));
scene.add(target);

// ---------- passive radar: receiver mast, transmitter direction, echo lines ----------
const radarObj = new THREE.Group(); scene.add(radarObj);
const RX = V(RADAR.rx), TXv = V(RADAR.tx);
const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.35, RX.y), new THREE.MeshStandardMaterial({color:0x8a8f98}));
mast.position.set(RX.x, RX.y/2, RX.z); radarObj.add(mast);
const panelA = new THREE.Mesh(new THREE.BoxGeometry(3, 2, 0.3), new THREE.MeshStandardMaterial({color:0xffd166, emissive:0x553300}));
panelA.position.copy(RX); panelA.lookAt(new THREE.Vector3(0, RX.y, 0)); radarObj.add(panelA);
function label(text, color) {
  const c = document.createElement('canvas'); c.width = 512; c.height = 96;
  const g = c.getContext('2d'); g.fillStyle = 'rgba(15,23,32,.8)'; g.fillRect(0, 0, 512, 96);
  g.fillStyle = color; g.font = 'bold 40px system-ui,sans-serif'; g.textAlign = 'center'; g.fillText(text, 256, 62);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({map: new THREE.CanvasTexture(c), depthTest:false}));
  sp.scale.set(24, 4.5, 1); return sp;
}
const rxLabel = label('Radar receiver', '#ffd166'); rxLabel.position.set(RX.x, RX.y + 8, RX.z); radarObj.add(rxLabel);
const txDir = TXv.clone().sub(RX).normalize();
const txLabel = label(`→ TV transmitter ${(RADAR.baseline/1000).toFixed(1)} km`, '#ff9f43');
radarObj.add(txLabel);
const mkLine = (col, dashed) => { const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
  const m = dashed ? new THREE.LineDashedMaterial({color:col, dashSize:2, gapSize:1.5}) : new THREE.LineBasicMaterial({color:col, transparent:true, opacity:.9});
  const l = new THREE.Line(g, m); radarObj.add(l); return l; };
const txLine = mkLine(0xff9f43, true), echoLine = mkLine(0x3ddc84, false);
const setLine = (l, a, b) => { const P = l.geometry.attributes.position; P.setXYZ(0, a.x, a.y, a.z); P.setXYZ(1, b.x, b.y, b.z); P.needsUpdate = true; if (l.material.isLineDashedMaterial) l.computeLineDistances(); };
const STAT = [['ON GROUND','#3a4654','#cfd8e3'], ['DETECTED','#1f8f4e','#eafff2'], ['MISSED','#a3332b','#ffecea'], ['IN CLUTTER NOTCH','#8a5a12','#fff4e0']];
const strip = $('strip'), sg = strip.getContext('2d');

function drawStrip(k) {
  const R = M.radar, W = strip.width, H = strip.height, padL = 56, padB = 34, padT = 12, w = W - padL - 10, h = H - padB - padT;
  const T = M.t[M.t.length-1];
  const fm = Math.max(5, ...R.fd.map(Math.abs)) * 1.15;
  const X = t => padL + t / T * w, Y = f => padT + (1 - (f + fm) / (2 * fm)) * h;
  sg.clearRect(0, 0, W, H);
  sg.fillStyle = 'rgba(255,90,90,.18)'; sg.fillRect(padL, Y(RADAR.notch), w, Y(-RADAR.notch) - Y(RADAR.notch));
  sg.strokeStyle = '#26323f'; sg.lineWidth = 1; sg.fillStyle = '#8fa3b8'; sg.font = '20px system-ui'; sg.textAlign = 'right';
  const step = fm > 40 ? 20 : fm > 15 ? 10 : 5;
  for (let f = -Math.floor(fm/step)*step; f <= fm; f += step) { sg.beginPath(); sg.moveTo(padL, Y(f)); sg.lineTo(padL + w, Y(f)); sg.stroke(); sg.fillText(f, padL - 8, Y(f) + 7); }
  sg.textAlign = 'left'; sg.fillText('Doppler [Hz] vs time', padL, H - 8);
  sg.strokeStyle = '#6b7785'; sg.lineWidth = 2; sg.beginPath(); let pen = false;
  R.rt.forEach((t, n) => { if (R.st[n] === 0) { pen = false; return; } const x = X(t), y = Y(R.fd[n]); pen ? sg.lineTo(x, y) : sg.moveTo(x, y); pen = true; });
  sg.stroke();
  for (let n = 0; n <= k; n++) {
    if (R.st[n] === 1 && R.mfd[n] !== null) { sg.fillStyle = '#4da3ff'; sg.fillRect(X(R.rt[n]) - 2.5, Y(R.mfd[n]) - 2.5, 5, 5); }
    else if (R.st[n] === 2 || R.st[n] === 3) { sg.fillStyle = '#ff5a5a'; sg.fillRect(X(R.rt[n]) - 1.5, Y(R.fd[n]) - 6, 3, 12); }
  }
  sg.strokeStyle = '#ffd166'; sg.lineWidth = 2; sg.beginPath(); sg.moveTo(X(simT), padT); sg.lineTo(X(simT), padT + h); sg.stroke();
}

let manual = false, DS = 1, M, refLine, trailLine, trailGeo, idx = 0, simT = 0, playing = true, speed = 1, follow = false, chase = false;

function loadMission(name) {
  M = DATA[name];
  $('desc').textContent = M.desc;
  if (refLine) { scene.remove(refLine, trailLine); }
  const refPts = M.r.map(V);
  const g = new THREE.BufferGeometry().setFromPoints(refPts);
  refLine = new THREE.Line(g, new THREE.LineDashedMaterial({color:0xffffff, dashSize:.6, gapSize:.4, transparent:true, opacity:.7}));
  refLine.computeLineDistances();
  trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(M.p.length*3), 3));
  trailLine = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({color:0xffb347}));
  scene.add(refLine, trailLine);
  // frame the camera on the whole path
  const box = new THREE.Box3().setFromPoints(refPts.concat([new THREE.Vector3()]));
  const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3()).length() || 10;
  controls.target.copy(c);
  camera.position.set(c.x + size*0.7, c.y + size*0.55, c.z + size*0.9);
  windArrow.position.set(c.x - size*0.4, 2, c.z + size*0.4);
  const hasR = !!M.radar; DS = 1;
  radarObj.visible = hasR; $('radar').style.display = hasR ? 'block' : 'none';
  if (hasR) {
    $('rname').textContent = `${RADAR.name} · ${RADAR.mhz.toFixed(0)} MHz`;
    const all = refPts.concat([RX]); const b2 = new THREE.Box3().setFromPoints(all);
    const c2 = b2.getCenter(new THREE.Vector3()), s2 = Math.max(b2.getSize(new THREE.Vector3()).length(), 60);
    controls.target.copy(c2); camera.position.set(c2.x + s2*0.55, c2.y + s2*0.6, c2.z + s2*0.85);
    const sc = Math.max(1, s2/150); DS = Math.max(1, s2/140);
    txLabel.position.copy(RX.clone().add(txDir.clone().multiplyScalar(Math.max(45, s2*0.18)))).add(new THREE.Vector3(0, 14*sc, 0)); rxLabel.scale.set(24*sc, 4.5*sc, 1); txLabel.scale.set(30*sc, 4.5*sc, 1);
  }
  drone.scale.setScalar(DS);
  scene.fog.near = Math.max(120, size*2); scene.fog.far = Math.max(400, size*6);
  simT = 0; idx = 0;
  $('motors').innerHTML = [1,2,3,4].map(i => `<div class="row"><span class="k">M${i}</span><span id="m${i}"></span></div><div class="bar"><i id="mb${i}"></i></div>`).join('');
}

const sel = $('mission');
const groups = {};
Object.keys(DATA).forEach(k => {
  const gname = DATA[k].group || 'Missions';
  if (!groups[gname]) { groups[gname] = document.createElement('optgroup'); groups[gname].label = gname; sel.appendChild(groups[gname]); }
  groups[gname].appendChild(new Option(DATA[k].title || k.replaceAll('_', ' ').replace(' wind', ' (wind)'), k));
});
sel.value = DATA.circle ? 'circle' : DATA.square ? 'square' : Object.keys(DATA)[0];
sel.onchange = () => loadMission(sel.value);
$('play').onclick = () => { playing = !playing; $('play').textContent = playing ? '❚❚ Pause' : '▶ Play'; $('play').classList.toggle('on', playing); };
$('speed').onchange = e => speed = +e.target.value;
$('follow').onclick = () => { follow = !follow; chase = false; $('follow').classList.toggle('on', follow); $('fpv').classList.remove('on'); };
$('fpv').onclick = () => { chase = !chase; follow = false; $('fpv').classList.toggle('on', chase); $('follow').classList.remove('on'); };
$('scrub').oninput = e => { simT = e.target.value/1000 * M.t[M.t.length-1]; };
addEventListener('keydown', e => {
  if (e.code === 'Space') { e.preventDefault(); $('play').click(); }
  if (e.code === 'ArrowRight') simT += 5;
  if (e.code === 'ArrowLeft') simT = Math.max(0, simT - 5);
  const n = '12345'.indexOf(e.key); if (n >= 0) { speed = [0.5,1,2,4,8][n]; $('speed').value = String(speed); }
});

const lerp = (a, b, f) => a + (b - a) * f;
const lerpAng = (a, b, f) => { let d = b - a; while (d > Math.PI) d -= 2*Math.PI; while (d < -Math.PI) d += 2*Math.PI; return a + d*f; };
const fmt = (x, d=1) => x.toFixed(d);
let last = performance.now(), blink = 0;

function frame(now) {
  const dt = Math.min((now - last)/1000, 0.1); last = now;
  const T = M.t[M.t.length-1];
  if (playing && !manual) simT = Math.min(simT + dt*speed, T);
  // find sample
  while (idx < M.t.length-2 && M.t[idx+1] <= simT) idx++;
  while (idx > 0 && M.t[idx] > simT) idx--;
  const i = idx, j = Math.min(i+1, M.t.length-1);
  const f = j > i ? (simT - M.t[i]) / (M.t[j] - M.t[i]) : 0;
  const p = [0,1,2].map(k => lerp(M.p[i][k], M.p[j][k], f));
  const e = [0,1].map(k => lerp(M.e[i][k], M.e[j][k], f)).concat([lerpAng(M.e[i][2], M.e[j][2], f)]);
  const pos = V(p);
  drone.position.copy(pos); drone.position.y += 0.04*S*DS;
  // sim ZYX euler (roll about x fwd, pitch about y left, yaw about z up) -> three axes
  drone.rotation.set(e[0], e[2], -e[1]);  // x: roll, y: yaw, z: -pitch (sim y-north = three -z)

  const m = M.m[i];
  props.forEach((pr, k) => {
    pr.rotation.y += pr.userData.dir * dt * speed * (m[k] * 25);
    pr.userData.disc.material.opacity = 0.05 + 0.25 * Math.min(m[k]/4, 1);
  });
  blink += dt; led.visible = (blink % 1) < 0.15;

  // trail
  const arr = trailGeo.attributes.position.array;
  for (let k = 0; k <= i; k++) { const q = M.p[k]; arr[3*k] = q[0]; arr[3*k+1] = q[2]; arr[3*k+2] = -q[1]; }
  trailGeo.setDrawRange(0, i+1); trailGeo.attributes.position.needsUpdate = true;
  dropGeo.attributes.position.setXYZ(0, pos.x, pos.y, pos.z); dropGeo.attributes.position.setXYZ(1, pos.x, 0, pos.z);
  dropGeo.attributes.position.needsUpdate = true; drop.computeLineDistances();
  target.position.copy(V(M.r[i]));
  const w = M.w[i], ws = Math.hypot(w[0], w[1], w[2]);
  windArrow.visible = ws > 0.1;
  if (ws > 0.1) { windArrow.setDirection(V(w).normalize()); windArrow.setLength(1 + ws*1.2, 0.6, 0.35); }

  // radar
  if (M.radar) {
    const R = M.radar, k = Math.max(0, Math.min(R.rt.length - 1, Math.floor(simT / (R.rt[1] - R.rt[0]))));
    const st = R.st[k], S3 = STAT[st];
    $('rstat').textContent = S3[0]; $('rstat').style.background = S3[1]; $('rstat').style.color = S3[2];
    $('rb').textContent = st ? fmt(R.rb[k], 0) + ' m' : '—';
    $('rfd').textContent = st ? fmt(R.fd[k], 1) + ' Hz' : '—';
    $('rsnr').textContent = st ? fmt(R.snr[k], 1) + ' dB' : '—';
    $('rpd').textContent = st ? fmt(R.pd[k] * 100, 0) + ' %' : '—';
    setLine(echoLine, pos, RX); echoLine.visible = st > 0;
    echoLine.material.color.set(st === 1 ? 0x3ddc84 : 0xff5a5a);
    setLine(txLine, pos, pos.clone().add(TXv.clone().sub(pos).normalize().multiplyScalar(Math.max(40, pos.distanceTo(RX) * 0.6))));
    txLine.visible = st > 0;
    drawStrip(k);
  }

  // cameras
  if (follow) { const d = pos.clone().sub(controls.target); controls.target.add(d); camera.position.add(d); }
  if (chase) {
    const yaw = e[2], back = new THREE.Vector3(-Math.cos(yaw), 0, Math.sin(yaw)).multiplyScalar(9 * DS);
    camera.position.lerp(pos.clone().add(back).add(new THREE.Vector3(0, 3.0 * DS, 0)), 0.08);
    controls.target.lerp(pos, 0.2);
  }
  sun.position.set(pos.x + 40, 80, pos.z + 30); sun.target.position.copy(pos);
  controls.update();

  // HUD
  const v = M.v[i], spd = Math.hypot(v[0], v[1], v[2]);
  const err = Math.hypot(p[0]-M.r[i][0], p[1]-M.r[i][1], p[2]-M.r[i][2]);
  const landed = simT > 2 && p[2] < 0.02 && spd < 0.05 && i > M.t.length*0.5;
  $('state').textContent = !playing ? '⏸ PAUSED' : landed ? '✔ LANDED' : p[2] < 0.02 ? '● ON PAD' : '▲ FLYING';
  $('phase').textContent = M.labels[M.s[i]] || '';
  $('alt').textContent = fmt(p[2], 2) + ' m';
  $('spd').textContent = fmt(spd, 2) + ' m/s';
  $('vz').textContent = fmt(v[2], 2) + ' m/s';
  $('pos').textContent = `${fmt(p[0])}, ${fmt(p[1])} m`;
  $('perr').textContent = fmt(err*100, 1) + ' cm';
  $('roll').textContent = fmt(e[0]*57.2958) + '°';
  $('pitch').textContent = fmt(e[1]*57.2958) + '°';
  $('yaw').textContent = fmt(((90 - e[2]*57.2958) % 360 + 360) % 360, 0) + '° (compass)';
  m.forEach((x, k) => { $('m'+(k+1)).textContent = fmt(x, 2) + ' N'; $('mb'+(k+1)).style.width = (x/6*100) + '%'; });
  $('wind').textContent = ws > 0.05 ? fmt(ws, 1) + ' m/s' : 'calm';
  $('time').textContent = `${fmt(simT)} / ${fmt(T, 0)} s  ×${speed}`;
  if (document.activeElement !== $('scrub')) $('scrub').value = simT / T * 1000;

  renderer.render(scene, camera);
  if (!manual) requestAnimationFrame(frame);
}
// Hook for scripted filming (make_video.py): step the clock and draw one frame at a time.
window.__viewer = {
  manual() { manual = true; },
  load(name) { sel.value = name; loadMission(name); },
  camera(mode) { follow = mode === 'follow'; chase = mode === 'chase'; },
  render(t, dtReal = 1 / 30) { simT = t; last = performance.now() - dtReal * 1000; frame(performance.now()); },
  duration() { return M.t[M.t.length - 1]; }
};
function resize() { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix(); }
addEventListener('resize', resize); resize();
loadMission(sel.value);
requestAnimationFrame(frame);
</script>
<script>
window.addEventListener('error', e => { if (String(e.message).match(/import|module|fetch/i)) document.getElementById('err').style.display='flex'; }, true);</script>
</body></html>
"""

def open_viewer():
    path = (RES / "viewer.html").resolve()
    if not path.exists():
        print("results/viewer.html not found - run  python make_viewer.py  first")
        return
    print(f"Opening {path} in your web browser ...")
    if not webbrowser.open(path.as_uri()):
        print("Could not start a browser automatically. Open this file in Chrome or Edge:\n  " + str(path))


if __name__ == "__main__":
    if "--open" in sys.argv:
        open_viewer()
    else:
        main()
        if "--no-open" not in sys.argv:
            open_viewer()
