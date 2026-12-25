// Forward kinematics of an arm exported by scripts/build_web.py (arm.json):
// the world pose of every drawn geom at joint angles q, computed the way
// MuJoCo's mj_kinematics does for a tree of hinge joints. The build checks this
// against MuJoCo itself, so the page needs no MuJoCo at runtime.
//
// arm.bodies[b] = {parent, pos, quat, joint, jpos, axis}: body b's offset from
// its parent (quaternions are MuJoCo's [w, x, y, z]); joint is the index into q
// of the hinge on this body (-1 for none), at jpos along axis in the body frame.
// arm.geoms[g] = {body, pos, quat}: the geom's offset in its body.
// Returns, per geom, {p: [3], R: [9] row-major}.

const mul = (a, b) => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
];

const normalize = (q) => {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
};

function matrix(q) {
  const [w, x, y, z] = q;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}

const apply = (R, v) => [
  R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
  R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
  R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
];

export function geomPoses(arm, q) {
  const xpos = [[0, 0, 0]];
  const xquat = [[1, 0, 0, 0]];
  for (let b = 1; b < arm.bodies.length; b++) {
    const B = arm.bodies[b];
    const pR = matrix(xquat[B.parent]);
    const d = apply(pR, B.pos);
    let p = [xpos[B.parent][0] + d[0], xpos[B.parent][1] + d[1], xpos[B.parent][2] + d[2]];
    let r = normalize(mul(xquat[B.parent], B.quat));
    if (B.joint >= 0) {
      // Rotate about the joint axis through the anchor, which stays fixed.
      const a = apply(matrix(r), B.jpos);
      const anchor = [p[0] + a[0], p[1] + a[1], p[2] + a[2]];
      const h = q[B.joint] / 2, s = Math.sin(h);
      r = normalize(mul(r, [Math.cos(h), s * B.axis[0], s * B.axis[1], s * B.axis[2]]));
      const back = apply(matrix(r), B.jpos);
      p = [anchor[0] - back[0], anchor[1] - back[1], anchor[2] - back[2]];
    }
    xpos[b] = p;
    xquat[b] = r;
  }
  return arm.geoms.map((g) => {
    const R = matrix(xquat[g.body]);
    const d = apply(R, g.pos);
    const p = xpos[g.body];
    return { p: [p[0] + d[0], p[1] + d[1], p[2] + d[2]], R: matrix(normalize(mul(xquat[g.body], g.quat))) };
  });
}
