// A three.js stage for robot arms: renderer, camera with orbit controls, soft
// key light and shadow floor, and `world`, a z-up group (MuJoCo's convention)
// inside three's y-up scene. Add arms and gizmos to `world`.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export function createStage(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.appendChild(renderer.domElement);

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

  // The part of the window the arm should fill, {x, y, w, h} in CSS pixels
  // (null: all of it). A view offset puts the orbit target at its centre.
  let region = null;
  function applyRegion() {
    const W = innerWidth, H = innerHeight;
    const r = region ?? { x: 0, y: 0, w: W, h: H };
    const dx = W / 2 - (r.x + r.w / 2), dy = H / 2 - (r.y + r.h / 2);
    if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) camera.clearViewOffset();
    else camera.setViewOffset(W, H, dx, dy, W, H);
    camera.updateProjectionMatrix();
  }

  addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight;
    renderer.setSize(innerWidth, innerHeight);
    applyRegion();
  });

  // Move the arm's area without refitting (the camera distance stays).
  function setRegion(r) {
    region = r;
    applyRegion();
  }

  // Fit the camera to `objects` within the region, keeping the viewing
  // direction. fill: the bounding sphere's diameter as a share of the region's
  // shorter side (the sphere is loose, so a little over 1 still fits the arm).
  function frame(objects, r = region, fill = 1.026) {
    region = r;
    world.updateMatrixWorld(true); // apply the z-up -> y-up turn before measuring
    const box = new THREE.Box3();
    for (const o of objects) box.expandByObject(o);
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const side = region ? Math.min(region.w, region.h) : Math.min(innerWidth, innerHeight);
    const tan = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const dir = camera.position.clone().sub(orbit.target).normalize();
    orbit.target.copy(sphere.center);
    camera.position.copy(sphere.center).addScaledVector(dir, (sphere.radius * innerHeight) / (tan * side * fill));
    applyRegion();
    orbit.update();
  }

  // Render every frame; onFirstFrame runs once, after the first render.
  function start(onFirstFrame) {
    let first = true;
    renderer.setAnimationLoop(() => {
      orbit.update();
      renderer.render(scene, camera);
      if (first) { first = false; onFirstFrame?.(); }
    });
  }

  return { renderer, scene, camera, orbit, world, frame, setRegion, start };
}
