// Drag an end-effector gizmo; ssik (compiled to WebAssembly) solves
// IK on every move; MuJoCo (WebAssembly) computes the link poses; three.js draws.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';
import loadMujoco from './vendor/mujoco/mujoco.js';
import loadSsik from './ssik.js';

const ARMS = {
  panda: { id: 1, label: 'Panda', tag: '7R', ghosts: 'an even spread of the self-motion samples' },
  z1: { id: 0, label: 'Z1', tag: '6R', ghosts: 'every branch' },
};
const MAX_SOL = 256;
const OK = new THREE.Color('#2f5bd3'), BAD = new THREE.Color('#d9573b');
const PORCELAIN = new THREE.Color('#f3f0ea'), GRAPHITE = new THREE.Color('#2a2f38');

const [mj, ik] = await Promise.all([loadMujoco(), loadSsik()]);

// --- three.js scene (MuJoCo is z-up; `world` turns it into three's y-up) ---
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.getElementById('view').appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
const camera = new THREE.PerspectiveCamera(32, innerWidth / innerHeight, 0.01, 50);
camera.position.set(1.9, 1.15, 1.75);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.target.set(0.25, 0.42, 0);
orbit.enableDamping = true;
orbit.minDistance = 0.8;
orbit.maxDistance = 5;
orbit.maxPolarAngle = Math.PI * 0.49;
const keyLight = new THREE.DirectionalLight('#fff6ea', 2.4);
keyLight.position.set(1.5, 3.5, 1.2);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.radius = 6;
keyLight.shadow.bias = -0.0004;
Object.assign(keyLight.shadow.camera, { left: -1.2, right: 1.2, top: 1.2, bottom: -1.2, near: 0.5, far: 8 });
scene.add(keyLight);
scene.add(new THREE.HemisphereLight('#ffffff', '#d9d0c0', 0.6));
const floor = new THREE.Mesh(new THREE.CircleGeometry(3, 64), new THREE.ShadowMaterial({ color: '#3a2f20', opacity: 0.16 }));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);
const world = new THREE.Group();
world.rotation.x = -Math.PI / 2;
scene.add(world);

const target = new THREE.Object3D();
world.add(target);
const gizmo = new TransformControls(camera, renderer.domElement);
gizmo.setSpace('local');
gizmo.setSize(0.65);
gizmo.attach(target);
scene.add(gizmo);
gizmo.addEventListener('dragging-changed', (e) => { orbit.enabled = !e.value; });

// Recolour three's stock gizmo to the page: X terracotta, Y sage, Z the page's
// ink blue, neutral parts in ink. Its hover highlight (yellow) becomes ink too.
const INK = new THREE.Color('#1d2430');
const GIZMO_PALETTE = new Map([
  [0xff0000, ['#c4553a', 0.95]], [0x00ff00, ['#5b8a68', 0.95]], [0x0000ff, ['#2f5bd3', 0.95]],
  [0xffff00, ['#1d2430', 0.12]], [0xffffff, ['#1d2430', 0.18]], [0x787878, ['#7a8190', 0.35]],
]);
const restyled = new Set();
gizmo._gizmo.traverse((o) => {
  const m = o.material;
  if (!m || restyled.has(m) || !m.visible) return;
  restyled.add(m);
  const style = GIZMO_PALETTE.get(m.color.getHex());
  if (!style) return;
  const transparentPlane = m.opacity < 0.9; // the translucent plane handles keep their lightness
  m.color.set(style[0]);
  m.opacity = transparentPlane ? Math.min(m.opacity, 0.22) : style[1];
});
const gizmoUpdate = gizmo._gizmo.updateMatrixWorld.bind(gizmo._gizmo);
gizmo._gizmo.updateMatrixWorld = (force) => {
  gizmoUpdate(force);
  gizmo._gizmo.traverse((o) => { if (o.material?.color?.getHex() === 0xffff00) o.material.color.copy(INK); });
};
gizmo.addEventListener('objectChange', () => solveAndShow());

// --- ssik in WebAssembly: one scratch buffer for target, seed and output ---
const heap = ik._malloc(8 * (16 + 7 + 7 + 7 + MAX_SOL * 7));
const H = () => new Float64Array(ik.HEAPF64.buffer, heap, 16 + 21 + MAX_SOL * 7);
const T_OFF = 0, SEED_OFF = 16, LO_OFF = 23, HI_OFF = 30, OUT_OFF = 37;

let cur = null; // the loaded arm

const N_GHOSTS = 8;

// One MuJoCo model per arm (Menagerie's own file). Each solution is drawn by
// setting its joints, running mj_kinematics, and placing a shared mesh per geom.
async function loadArm(key) {
  const t0 = performance.now();
  const arm = ARMS[key];
  const base = `arms/${key}/`;
  const meta = await (await fetch(base + 'arm.json')).json();
  const vfs = new mj.MjVFS();
  await Promise.all(meta.files.map(async (f) => {
    vfs.addBuffer(f, new Uint8Array(await (await fetch(base + f)).arrayBuffer()));
  }));
  const tf = performance.now();
  const model = mj.MjModel.from_xml_path(meta.model, vfs);
  vfs.delete();
  const data = new mj.MjData(model);
  const jointAdr = meta.joints.map((n) => model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT.value, n)]);
  const dof = ik._ssik_dof(arm.id);
  if (jointAdr.length !== dof) throw new Error(`${key}: ${jointAdr.length} joints in arm.json, ssik has ${dof}`);

  const geomCache = new Map();
  const geoms = [];
  for (let g = 0; g < model.ngeom; g++) {
    if (model.geom_group[g] > 2) continue; // Menagerie puts collision geoms in group 3
    const geometry = makeGeometry(model, g, geomCache);
    if (geometry) geoms.push({ g, geometry });
  }
  const makeCopy = (materialFor, shadow) => geoms.map(({ g, geometry }) => {
    const mesh = new THREE.Mesh(geometry, materialFor(g));
    mesh.matrixAutoUpdate = false;
    mesh.castShadow = shadow;
    mesh.visible = false;
    world.add(mesh);
    return mesh;
  });
  const solidMeshes = makeCopy((g) => {
    const m = model.geom_matid[g];
    const rgba = m >= 0 ? model.mat_rgba.slice(4 * m, 4 * m + 4) : model.geom_rgba.slice(4 * g, 4 * g + 4);
    // Menagerie's palette, recast: light parts porcelain, dark parts graphite.
    return 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2] > 0.35 ? solidLight : solidDark;
  }, true);
  const ghosts = Array.from({ length: N_GHOSTS }, () => {
    const material = ghostMaterial();
    return { material, meshes: makeCopy(() => material, false) };
  });

  ik._ssik_limits(arm.id, heap + 8 * LO_OFF, heap + 8 * HI_OFF);
  const lo = Array.from(H().subarray(LO_OFF, LO_OFF + dof));
  const hi = Array.from(H().subarray(HI_OFF, HI_OFF + dof));
  const T = new THREE.Matrix4().set(...meta.home_T);
  const home = { p: new THREE.Vector3(), q: new THREE.Quaternion() };
  T.decompose(home.p, home.q, new THREE.Vector3());
  console.log(`${key}: fetch ${(tf - t0).toFixed(0)} ms, compile ${(performance.now() - tf).toFixed(0)} ms, ${geoms.length} geoms, ${geomCache.size} meshes`);
  return { key, arm, meta, model, data, jointAdr, geoms, solidMeshes, ghosts, dof, lo, hi, home, solid: meta.home_q.slice(), all: [] };
}

function makeGeometry(model, g, cache) {
  const type = model.geom_type[g];
  const s = model.geom_size.slice(3 * g, 3 * g + 3);
  if (type === mj.mjtGeom.mjGEOM_MESH.value) {
    const id = model.geom_dataid[g];
    if (cache.has(id)) return cache.get(id);
    const va = model.mesh_vertadr[id], vn = model.mesh_vertnum[id];
    const fa = model.mesh_faceadr[id], fn = model.mesh_facenum[id];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(model.mesh_vert.subarray(3 * va, 3 * (va + vn))), 3));
    geo.setIndex(Array.from(model.mesh_face.subarray(3 * fa, 3 * (fa + fn))));
    const smooth = toCreasedNormals(geo, Math.PI / 5);
    cache.set(id, smooth);
    return smooth;
  }
  if (type === mj.mjtGeom.mjGEOM_SPHERE.value) return new THREE.SphereGeometry(s[0], 24, 16);
  if (type === mj.mjtGeom.mjGEOM_CAPSULE.value) return new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 16).rotateX(Math.PI / 2);
  if (type === mj.mjtGeom.mjGEOM_CYLINDER.value) return new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24).rotateX(Math.PI / 2);
  if (type === mj.mjtGeom.mjGEOM_BOX.value) return new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
  return null;
}

// Both arms load once and stay in memory; switching only flips visibility.
const loaded = new Map();
function getArm(key) {
  if (!loaded.has(key)) loaded.set(key, loadArm(key));
  return loaded.get(key);
}

const solidLight = new THREE.MeshPhysicalMaterial({ color: PORCELAIN, roughness: 0.38, clearcoat: 0.35, clearcoatRoughness: 0.5 });
const solidDark = new THREE.MeshPhysicalMaterial({ color: GRAPHITE, roughness: 0.55, metalness: 0.15 });

// Ghosts: a rim-lit silhouette (Fresnel), clear where the surface faces you.
function ghostMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { color: { value: OK.clone() } },
    transparent: true, depthWrite: false,
    vertexShader: `varying vec3 vN; varying vec3 vV;
      void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform vec3 color; varying vec3 vN; varying vec3 vV;
      void main() { float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.2);
        gl_FragColor = vec4(color, mix(0.03, 0.75, f)); }`,
  });
}

const inLimits = (q) => q.every((v, i) => [v, v - 2 * Math.PI, v + 2 * Math.PI].some((w) => w >= cur.lo[i] - 1e-9 && w <= cur.hi[i] + 1e-9));

function targetMatrix() {
  target.updateMatrix();
  const e = target.matrix.elements; // column-major; ssik wants row-major
  const h = H();
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) h[T_OFF + 4 * r + c] = e[4 * c + r];
}

function solve(respectLimits, seed, max) {
  const h = H();
  if (seed) h.set(seed, SEED_OFF);
  const n = ik._ssik_solve(cur.arm.id, heap + 8 * T_OFF, respectLimits ? 1 : 0, seed ? heap + 8 * SEED_OFF : 0, max, heap + 8 * OUT_OFF, MAX_SOL);
  const out = H();
  return Array.from({ length: n }, (_, i) => Array.from(out.subarray(OUT_OFF + cur.dof * i, OUT_OFF + cur.dof * (i + 1))));
}

let lastMs = 0;
function solveAndShow() {
  if (!cur) return;
  targetMatrix();
  const t0 = performance.now();
  const all = solve(false, null, -1);
  const nearest = solve(true, cur.solid, 1);
  lastMs = performance.now() - t0;
  cur.all = all;
  const reachable = nearest.length > 0;
  if (reachable) cur.solid = nearest[0];
  show(all, reachable);
}

// Pose the model at q and copy each drawn geom's world pose into `meshes`.
function poseInto(q, meshes) {
  const qpos = cur.data.qpos;
  cur.jointAdr.forEach((a, i) => { qpos[a] = q[i]; });
  mj.mj_kinematics(cur.model, cur.data);
  const xp = cur.data.geom_xpos, xm = cur.data.geom_xmat;
  cur.geoms.forEach(({ g }, j) => {
    const p = 3 * g, r = 9 * g;
    meshes[j].matrix.set(xm[r], xm[r + 1], xm[r + 2], xp[p], xm[r + 3], xm[r + 4], xm[r + 5], xp[p + 1], xm[r + 6], xm[r + 7], xm[r + 8], xp[p + 2], 0, 0, 0, 1);
  });
}

const sameMatrix = (a, b) => a.elements.every((v, i) => Math.abs(v - b.elements[i]) < 1e-4);

// Show every solution ("all") or only what the arm can use ("limits").
let mode = 'limits';

// Shift each joint by whole turns into its limits where it can be (chart q(t)
// returns angles without that wrap).
const intoLimits = (q) => q.map((v, i) => {
  for (const k of [0, -1, 1, -2, 2]) { const w = v + 2 * Math.PI * k; if (w >= cur.lo[i] - 1e-9 && w <= cur.hi[i] + 1e-9) return w; }
  return v;
});

// Panda: the self-motion chart the solid arm is on, its parameter t (joint 7's
// angle) and the in-limit arc containing t. Charts are rebuilt for the current
// target (ssik_cpp/chart.hpp, microseconds). Scratch space: the output region.
const CH = OUT_OFF;
function solidChart() {
  if (cur.key !== 'panda') return null;
  ik._ssik_panda_charts(heap + 8 * T_OFF);
  H().set(cur.solid, CH);
  const c = ik._ssik_panda_locate(heap + 8 * CH, heap + 8 * (CH + 7));
  if (c < 0) return null;
  const t = H()[CH + 7];
  const n = ik._ssik_panda_in_limits(c, heap + 8 * (CH + 8), 16);
  const h = H();
  const arcs = Array.from({ length: n }, (_, i) => [h[CH + 8 + 2 * i], h[CH + 9 + 2 * i]]);
  const arc = arcs.find(([lo, hi]) => t >= lo - 1e-6 && t <= hi + 1e-6) ?? null;
  return { c, t, arc };
}
function chartQ(c, t) {
  if (!ik._ssik_panda_q(c, t, heap + 8 * (CH + 40))) return null;
  return intoLimits(Array.from(H().subarray(CH + 40, CH + 47)));
}

function ghostSet(all, chart) {
  const k = cur.ghosts.length;
  const spread = (list) => (list.length <= k ? list : Array.from({ length: k }, (_, i) => list[Math.floor((i * list.length) / k)]));
  if (mode === 'all') return spread(all);
  if (chart?.arc && chart.arc[1] - chart.arc[0] > 1e-3) {
    // A fan along the solid arm's own in-limit elbow arc.
    const [a, b] = chart.arc;
    return Array.from({ length: k }, (_, i) => chartQ(chart.c, a + ((b - a) * (i + 0.5)) / k)).filter(Boolean);
  }
  return spread(all.filter(inLimits));
}

const elbow = document.getElementById('elbow');
const elbowInput = document.getElementById('elbow-t');
elbowInput.addEventListener('input', () => {
  const q = cur.chart && chartQ(cur.chart.c, +elbowInput.value);
  if (q) { cur.solid = q; show(cur.all, true); }
});

function show(all, reachable) {
  const chart = solidChart();
  cur.chart = chart;
  poseInto(cur.solid, cur.solidMeshes);
  for (const m of cur.solidMeshes) m.visible = true;
  // A ghost link that sits exactly where the solid arm's does (the base, shared
  // links, the solid arm's own branch) is not drawn: a ghost shows how it differs.
  const pick = ghostSet(all, chart);
  cur.ghosts.forEach((ghost, i) => {
    const q = pick[i];
    if (!q) { for (const m of ghost.meshes) m.visible = false; return; }
    ghost.material.uniforms.color.value.copy(inLimits(q) ? OK : BAD);
    poseInto(q, ghost.meshes);
    ghost.meshes.forEach((m, j) => { m.visible = !sameMatrix(m.matrix, cur.solidMeshes[j].matrix); });
  });

  const nIn = all.filter(inLimits).length;
  const big = document.getElementById('n-all'), cap = document.getElementById('cap'), note = document.getElementById('note');
  if (cur.key === 'panda') {
    big.textContent = all.length ? '∞' : '0';
    const deg = chart?.arc ? Math.round(((chart.arc[1] - chart.arc[0]) * 180) / Math.PI) : null;
    cap.innerHTML = deg !== null ? `postures hold this pose · <b>${deg}°</b> elbow swing within limits` : 'postures hold this pose';
    note.textContent = `A seven-joint arm can swing its elbow while the hand holds still. ssik samples that swing: ${all.length} postures here, ${nIn} within the joint limits.`;
  } else {
    big.textContent = all.length;
    cap.innerHTML = `exact solutions · <b>${nIn}</b> within joint limits`;
    note.textContent = 'The Z1’s shoulder and elbow bend only one way, so most of its exact solutions are out of its reach.';
  }
  document.getElementById('timing').textContent = `${lastMs.toFixed(2)} ms per move, in WebAssembly`;
  document.getElementById('status').textContent = reachable ? '' : 'Out of reach within the joint limits.';

  const sliding = chart?.arc && chart.arc[1] - chart.arc[0] > 1e-3;
  elbow.classList.toggle('off', !sliding);
  if (sliding) {
    elbowInput.min = chart.arc[0];
    elbowInput.max = chart.arc[1];
    elbowInput.value = chart.t;
  }
}

function setShowMode(m) {
  mode = m;
  for (const b of document.querySelectorAll('#mode button')) b.classList.toggle('on', b.dataset.mode === m);
  if (cur) show(cur.all, true);
}
for (const b of document.querySelectorAll('#mode button')) b.onclick = () => setShowMode(b.dataset.mode);

function cycle() {
  const options = cur.all.filter(inLimits);
  if (options.length < 2) return;
  const d = (q) => Math.max(...q.map((v, i) => Math.abs(Math.atan2(Math.sin(v - cur.solid[i]), Math.cos(v - cur.solid[i])))));
  const i = options.findIndex((q) => d(q) < 1e-6);
  cur.solid = options[(i + 1) % options.length];
  show(cur.all, true);
}

async function select(key) {
  const next = await getArm(key);
  if (cur) {
    cur.lastTarget = { p: target.position.clone(), q: target.quaternion.clone() };
    for (const m of [...cur.solidMeshes, ...cur.ghosts.flatMap((g) => g.meshes)]) m.visible = false;
  }
  cur = next;
  const t = cur.lastTarget ?? cur.home;
  target.position.copy(t.p);
  target.quaternion.copy(t.q);
  for (const b of document.querySelectorAll('#arms button')) b.classList.toggle('on', b.dataset.key === key);
  history.replaceState(null, '', `?arm=${key}`);
  solveAndShow();
  frame();
}

// Fit the camera to the solid arm, keeping the current viewing direction.
function frame() {
  world.updateMatrixWorld(true); // apply the z-up -> y-up turn before measuring
  const box = new THREE.Box3();
  for (const m of cur.solidMeshes) box.expandByObject(m);
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  const dir = camera.position.clone().sub(orbit.target).normalize();
  orbit.target.copy(sphere.center);
  camera.position.copy(sphere.center).addScaledVector(dir, sphere.radius * 3.4);
  gizmo.setSize(0.55);
  orbit.update();
}

const setMode = (mode) => gizmo.setMode(mode);
addEventListener('keydown', (e) => {
  if (e.key === 'w') setMode('translate');
  if (e.key === 'e') setMode('rotate');
  if (e.key === 'c') cycle();
  if (e.key === 'a') setShowMode(mode === 'all' ? 'limits' : 'all');
});
for (const [key, arm] of Object.entries(ARMS)) {
  const b = document.createElement('button');
  b.innerHTML = `${arm.label}<small>${arm.tag}</small>`;
  b.dataset.key = key;
  b.onclick = () => select(key);
  document.getElementById('arms').appendChild(b);
}
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

const first = new URLSearchParams(location.search).get('arm') || 'panda';
await select(first);
for (const k of Object.keys(ARMS)) if (k !== first) getArm(k); // warm the other arm in the background
document.getElementById('loading').remove();
for (const el of document.querySelectorAll('.chrome')) el.classList.remove('hide');
renderer.setAnimationLoop(() => { orbit.update(); renderer.render(scene, camera); });
