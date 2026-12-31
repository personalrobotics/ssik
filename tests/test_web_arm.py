"""The viewer must use the same rigid offsets as MuJoCo, even near alignment."""

import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import web_arm  # type: ignore[import-not-found]  # noqa: E402


@pytest.mark.parametrize("tilt", [0.31, 2e-6])
def test_geom_pose_matches_mujoco(tilt: float) -> None:
    # Nearly match the body and inertia frames, with and without a translation.
    # At the smaller tilt the inertia frame itself snaps to the body rotation.
    model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <compiler angle="radian"/>
      <default><geom type="box" size=".1 .1 .1"/></default>
      <worldbody>
        <body pos=".1 0 .3" euler=".2 0 0">
          <joint type="hinge"/>
          <inertial pos="0 0 .1" euler="0 {tilt} 0" mass="1" diaginertia="1 1 1"/>
          <geom euler="0 0 2e-6"/>
          <geom pos=".2 0 0" euler="0 0 2e-6"/>
          <geom pos="0 0 .1" euler="0 {tilt + 1.8e-6} 0"/>
          <geom pos=".2 0 0" euler="0 {tilt + 1.8e-6} 0"/>
          <geom pos=".2 0 0" euler="0 .5 .1"/>
        </body>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    data.qpos[0] = 0.7
    mujoco.mj_forward(model, data)
    for g in range(model.ngeom):
        pos, quat = web_arm._geom_pose(model, g)
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, quat)
        body = model.geom_bodyid[g]
        r = data.xmat[body].reshape(3, 3)
        np.testing.assert_allclose(data.xpos[body] + r @ pos, data.geom_xpos[g], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            (r @ rot.reshape(3, 3)).ravel(), data.geom_xmat[g], atol=1e-12, rtol=0
        )
