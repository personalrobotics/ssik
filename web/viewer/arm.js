// An arm exported by scripts/web_arm.py: its kinematic tree (arm.json) and its
// visual meshes (arm.glb). Load it once, then make as many drawn copies as you
// need (a solid arm, ghosts) and pose each at joint angles q.
//
//   const arm = await loadArm(meta, glbBytes);
//   const solid = arm.copy(world, (geom) => (geom.dark ? graphite : porcelain), { shadow: true });
//   solid.pose(q);
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';
import { geomPoses } from './kinematics.js';

const gltfLoader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);

// Fetch arm.json and arm.glb from a directory URL (ending in '/').
export async function fetchArm(base) {
  const [meta, glb] = await Promise.all([
    fetch(base + 'arm.json').then((r) => r.json()),
    fetch(base + 'arm.glb').then((r) => r.arrayBuffer()),
  ]);
  return { meta, glb };
}

export async function loadArm(meta, glb) {
  const gltf = await gltfLoader.parseAsync(glb, '');
  gltf.scene.updateMatrixWorld(true);
  const cache = new Map();
  // Per geom: a shared geometry, and the transform to apply before the geom's
  // pose (for a mesh, gltfpack's dequantization; for a primitive, identity).
  const shapes = meta.geoms.map((g) => ({ ...(g.mesh ? meshFrom(gltf, g.mesh, cache) : primitive(g)), dark: g.dark }));
  return new Arm(meta, shapes);
}

class Arm {
  constructor(meta, shapes) {
    this.meta = meta;
    this.dof = meta.joints.length;
    this.shapes = shapes;
  }

  // A drawn copy under `parent`; materialFor(shape) picks each geom's material.
  copy(parent, materialFor, { shadow = false } = {}) {
    const meshes = this.shapes.map((s) => {
      const mesh = new THREE.Mesh(s.geometry, materialFor(s));
      mesh.matrixAutoUpdate = false;
      mesh.castShadow = shadow;
      mesh.visible = false;
      parent.add(mesh);
      return mesh;
    });
    return new ArmCopy(this, meshes);
  }
}

const pose = new THREE.Matrix4();

class ArmCopy {
  constructor(arm, meshes) {
    this.arm = arm;
    this.meshes = meshes;
  }

  // Place every geom for joint angles q (in arm.json's joint order) and show it.
  pose(q) {
    geomPoses(this.arm.meta, q).forEach(({ p, R }, j) => {
      pose.set(R[0], R[1], R[2], p[0], R[3], R[4], R[5], p[1], R[6], R[7], R[8], p[2], 0, 0, 0, 1);
      this.meshes[j].matrix.multiplyMatrices(pose, this.arm.shapes[j].local);
      this.meshes[j].visible = true;
    });
  }

  hide() { for (const m of this.meshes) m.visible = false; }

  // Hide the links that sit where `other`'s do, so only the differences show.
  hideShared(other, tol = 1e-4) {
    this.meshes.forEach((m, j) => {
      const a = m.matrix.elements, b = other.meshes[j].matrix.elements;
      if (a.every((v, i) => Math.abs(v - b[i]) < tol)) m.visible = false;
    });
  }
}

function meshFrom(gltf, name, cache) {
  if (!cache.has(name)) {
    const node = gltf.scene.getObjectByName(name);
    const mesh = node?.isMesh ? node : node?.getObjectByProperty('isMesh', true);
    if (!mesh) throw new Error(`arm.glb has no mesh ${name}`);
    cache.set(name, { geometry: toCreasedNormals(mesh.geometry, Math.PI / 5), local: mesh.matrixWorld.clone() });
  }
  return cache.get(name);
}

// MuJoCo primitives, sized as MuJoCo does (half-lengths); its cylinders and
// capsules run along z, three's along y.
function primitive({ shape, size: s }) {
  const geometry = {
    sphere: () => new THREE.SphereGeometry(s[0], 24, 16),
    capsule: () => new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 16).rotateX(Math.PI / 2),
    cylinder: () => new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24).rotateX(Math.PI / 2),
    box: () => new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]),
  }[shape]();
  return { geometry, local: new THREE.Matrix4() };
}
