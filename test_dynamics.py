"""Runtime smoke test for the corrected RRP model with provisional servo tuning."""
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent
model = mujoco.MjModel.from_xml_path(str(ROOT/'robot.xml'))
data = mujoco.MjData(model)
assert (model.nq, model.nv, model.nu) == (3, 3, 3)
def reset():
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model,data)

for i, requested in enumerate((0.6,0.6,0.015)):
    reset()
    start=float(data.qpos[i]); low,high=model.actuator_ctrlrange[i]
    change=min(requested,(high-start)*0.8)
    if change<1e-6:
        change=-min(requested,(start-low)*0.8)
    assert abs(change)>1e-6
    target=start+change; data.ctrl[i]=target
    q=[]
    for _ in range(round(3/model.opt.timestep)):
        mujoco.mj_step(model,data); q.append(float(data.qpos[i]))
    q=np.array(q); overshoot=max(0., float(np.max((q-target)*np.sign(change))/abs(change)*100.))
    error=np.abs(q-target); outside=np.flatnonzero(error>0.02*abs(change))
    settling=(outside[-1]+2)*model.opt.timestep if len(outside) else 0.
    print(f'Joint {i+1}: overshoot {overshoot:.3f}%, 2% settling time {settling:.3f}s, final {q[-1]:.6f}')
    assert np.isfinite(q).all() and overshoot<2.0 and error[-1]<0.02*abs(change)

reset()
fixed_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'link2')
slide_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'link3')
tcp_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,'pen_tcp')
before=data.xpos[[fixed_id,slide_id]].copy(); tip=data.site_xpos[tcp_id].copy()
step=min(0.01,(model.jnt_range[2,1]-data.qpos[2])*0.8)
if step<1e-6:step=-min(0.01,(data.qpos[2]-model.jnt_range[2,0])*0.8)
data.qpos[2]+=step;mujoco.mj_forward(model,data)
assert np.allclose(data.xpos[fixed_id],before[0],atol=1e-8)
assert np.allclose(data.xpos[slide_id]-before[1],[0,0,-step],atol=1e-8)
assert np.allclose(data.site_xpos[tcp_id]-tip,[0,0,-step],atol=1e-8)
print(f'PASS: q3 moved {step*1000:.3f} mm, link2 stayed fixed and the TCP translated correctly.')

# Validate the selected upward-reference bounds and the new downward-positive q3.
import json
info=json.loads((ROOT/'cad_info.json').read_text()); cfg=json.loads((ROOT/'config.json').read_text())
limits=info['q3_geometry_limits']; drawing_z=cfg['reference']['drawing_plane_z_m']; stroke=limits['operating_range_m'][1]
low,high=limits['selected_upward_range_from_rack_zero_m']
assert np.isclose(high-low,stroke)
reset(); assert np.isclose(data.site_xpos[tcp_id,2],drawing_z+stroke,atol=1e-7)
key=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,'q3_max_down')
mujoco.mj_resetDataKeyframe(model,data,key);mujoco.mj_forward(model,data)
assert np.isclose(data.qpos[2],stroke)
assert np.isclose(data.site_xpos[tcp_id,2],drawing_z,atol=1e-7)
assert np.isclose(limits['zero_shift_from_cad_m'],limits['rack_zero_shift_from_cad_m']+high)
assert np.isclose(limits['zero_shift_from_cad_m']-stroke,limits['rack_zero_shift_from_cad_m']+low)
print(f'PASS: q3 range [0, {stroke*1000:.3f}] mm; zero raised, max lowered, TCP reaches drawing plane.')
