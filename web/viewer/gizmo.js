// An end-effector target with three's translate/rotate gizmo, recoloured to a
// palette. `target` lives in the stage's z-up world; onChange fires on drags.
import * as THREE from 'three';
import { TransformControls } from 'three/addons/controls/TransformControls.js';

// three's stock gizmo colours -> [colour, opacity]. Its hover highlight is
// three's yellow, so `palette.hover` also repaints it after every update.
export const PAGE_PALETTE = {
  x: '#c4553a', y: '#5b8a68', z: '#2f5bd3', hover: '#1d2430', neutral: '#1d2430', shaft: '#7a8190',
};

export function createGizmo(stage, palette = PAGE_PALETTE) {
  const target = new THREE.Object3D();
  stage.world.add(target);
  const controls = new TransformControls(stage.camera, stage.renderer.domElement);
  controls.setSpace('local');
  controls.setSize(0.55);
  controls.attach(target);
  stage.scene.add(controls);
  controls.addEventListener('dragging-changed', (e) => { stage.orbit.enabled = !e.value; });

  const styles = new Map([
    [0xff0000, [palette.x, 0.95]], [0x00ff00, [palette.y, 0.95]], [0x0000ff, [palette.z, 0.95]],
    [0xffff00, [palette.hover, 0.12]], [0xffffff, [palette.neutral, 0.18]], [0x787878, [palette.shaft, 0.35]],
  ]);
  const restyled = new Set();
  controls._gizmo.traverse((o) => {
    const m = o.material;
    if (!m || restyled.has(m) || !m.visible) return;
    restyled.add(m);
    const style = styles.get(m.color.getHex());
    if (!style) return;
    const transparentPlane = m.opacity < 0.9; // the translucent plane handles keep their lightness
    m.color.set(style[0]);
    m.opacity = transparentPlane ? Math.min(m.opacity, 0.22) : style[1];
  });
  const hover = new THREE.Color(palette.hover);
  const update = controls._gizmo.updateMatrixWorld.bind(controls._gizmo);
  controls._gizmo.updateMatrixWorld = (force) => {
    update(force);
    controls._gizmo.traverse((o) => { if (o.material?.color?.getHex() === 0xffff00) o.material.color.copy(hover); });
  };

  // The target as a row-major 4x4 in the world frame.
  function targetRowMajor() {
    target.updateMatrix();
    const e = target.matrix.elements; // three is column-major
    return Array.from({ length: 16 }, (_, i) => e[4 * (i % 4) + Math.floor(i / 4)]);
  }
  function setTarget(p, q) { target.position.copy(p); target.quaternion.copy(q); }
  const onChange = (f) => controls.addEventListener('objectChange', f);

  return { target, controls, targetRowMajor, setTarget, onChange };
}
