// Self-collision for arms exported by scripts/web_arm.py: MuJoCo's own
// collision pipeline (collide.js / collide.wasm, built by scripts/build_web.py
// from web/mujoco_collide.cc) on each arm's collision.mjb. The build checks it
// against Python MuJoCo on the full Menagerie model.
//
//   const collider = await loadCollider('./collide.js');
//   const panda = collider.add(await (await fetch('arms/panda/collision.mjb')).arrayBuffer());
//   panda.collides(q)   // q in arm.json's joint order
//
// It is about 440 KB gzipped, so load it only when someone asks for it.

export async function loadCollider(moduleUrl) {
  const { default: load } = await import(moduleUrl);
  const m = await load();
  return {
    // Load one arm's collision.mjb; returns its checker.
    add(mjb) {
      const bytes = new Uint8Array(mjb);
      const at = m._malloc(bytes.length);
      m.HEAPU8.set(bytes, at);
      const model = m._collide_load(at, bytes.length); // MuJoCo copies the model out of the buffer
      m._free(at);
      if (model < 0) throw new Error('MuJoCo could not load the collision model');
      const q = m._malloc(8 * 32);
      const contacts = (qv) => {
        new Float64Array(m.HEAPF64.buffer, q, qv.length).set(qv);
        return m._collide_count(model, q);
      };
      // contacts: how many of MuJoCo's contacts penetrate at q; collides: any.
      return { contacts, collides: (qv) => contacts(qv) > 0 };
    },
  };
}
