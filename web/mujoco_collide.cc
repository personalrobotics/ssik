// MuJoCo's collision detection, alone, for the page's collision-free filter.
// scripts/build_web.py links this against a MuJoCo built with Emscripten from
// the release that matches the Python mujoco, keeping only what these calls
// reach (no XML compiler), and checks it against Python MuJoCo.
//
//   int collide_load(const void* mjb, int size)   -> a model handle, or -1
//   int collide_count(int model, const double* q) -> contacts with dist < 0
//
// mjb is a compiled model (mj_saveModel) holding only the collision geoms;
// q is its qpos (scripts/web_arm.py checks that qpos is the arm's q in
// order). A contact is any pair MuJoCo's own collision pipeline reports, so
// the model's contype/conaffinity, excludes and parent filtering all apply.
#include <emscripten.h>
#include <mujoco/mujoco.h>

#include <vector>

namespace {
struct Loaded {
  mjModel* m;
  mjData* d;
};
std::vector<Loaded> models;
}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int collide_load(const void* mjb, int size) {
  mjModel* m = mj_loadModelBuffer(mjb, size);
  if (!m) return -1;
  models.push_back({m, mj_makeData(m)});
  return static_cast<int>(models.size()) - 1;
}

EMSCRIPTEN_KEEPALIVE int collide_count(int model, const double* q) {
  const Loaded& l = models[model];
  for (int i = 0; i < l.m->nq; ++i) l.d->qpos[i] = q[i];
  mj_kinematics(l.m, l.d);
  mj_comPos(l.m, l.d);
  mj_collision(l.m, l.d);
  int n = 0;
  for (int i = 0; i < l.d->ncon; ++i) n += l.d->contact[i].dist < 0;
  return n;
}

}  // extern "C"
