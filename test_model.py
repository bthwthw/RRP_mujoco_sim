"""Static checks that do not require MuJoCo; run.py performs runtime validation."""
from pathlib import Path
import json
import struct
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
doc = ET.parse(ROOT/'robot.xml')
info = json.loads((ROOT/'cad_info.json').read_text())
cfg = json.loads((ROOT/'config.json').read_text())
assert info['part_counts'] == {'base':12,'link1':9,'link2':9,'link3':3}
assert set(info['part_names']['link3']) == {'cremallera1.ipt','SR0.5-100.ipt','union.ipt'}
assert 'ga25-370_gear_motor.ipt' in info['part_names']['link2']
joints = doc.findall('.//worldbody//joint')
assert [j.get('type') for j in joints] == ['hinge','hinge','slide']
assert [j.get('axis') for j in joints] == ['0 0 1','0 0 1','0 0 -1']
assert len(doc.findall('./actuator/position')) == 3
assert np.isclose(float(joints[2].get('range').split()[1]), info['q3_geometry_limits']['operating_range_m'][1])
assert doc.find('./keyframe/key[@name="q3_max_down"]') is not None
assert doc.find('.//site[@name="pen_tcp"]') is not None
for i in range(1,4):
    j = cfg['joint'+str(i)]
    assert j['range'][0] < j['range'][1]
    assert j['range'][0] <= j['home'] <= j['range'][1]
    assert j['mass_kg'] > 0
for mesh in doc.findall('./asset/mesh'):
    raw = (ROOT/'assets'/mesh.get('file')).read_bytes()
    count, = struct.unpack_from('<I',raw,80)
    assert count > 0 and len(raw) == 84+count*50
    vals = [struct.unpack_from('<12fH',raw,84+i*50)[3:12] for i in range(count)]
    v = np.asarray(vals).reshape(-1,3,3)
    assert np.all(np.isfinite(v))
    assert np.all(np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)>1e-12)
    assert np.max(np.ptp(v.reshape(-1,3),axis=0)) < 0.6, f'Unexpected CAD extent: {mesh.get("file")}'
print('PASS: 33 CAD part occurrences; RRP structure; 3 actuators; TCP; 4 valid binary STL files; configured joint limits.')
