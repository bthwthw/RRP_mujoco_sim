"""Offline CAD proxy/mesh preview; this is not a MuJoCo rendering."""
from pathlib import Path
import json
import struct

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

root = Path(__file__).resolve().parent
info = json.loads((root / 'cad_info.json').read_text())
origins = [np.zeros(3), info['joint1_xyz_m'], info['joint2_xyz_m'], info['joint3_reference_xyz_m']]
colors = ['#777f88', '#388ac4', '#439f9a', '#df9a49']
fig = plt.figure(figsize=(10, 7), facecolor='white')
ax = fig.add_subplot(111, projection='3d')
whole = []
for g, origin, color in zip(['base','link1','link2','link3'], origins, colors):
    data = (root/'assets'/f'{g}.stl').read_bytes()
    n, = struct.unpack_from('<I', data, 80)
    tris = np.array([struct.unpack_from('<12fH',data,84+i*50)[3:12] for i in range(n)]).reshape(-1,3,3)
    tris = (tris + origin)*1000
    whole.append(tris.reshape(-1,3))
    ax.add_collection3d(Poly3DCollection(tris, facecolors=color, edgecolors=(0,0,0,0.12), linewidths=.2, alpha=.85))
for i,p in enumerate(origins[1:],1):
    p=np.asarray(p)*1000; ax.scatter(*p,color='black',s=25); ax.text(*(p+[0,0,8]),f'J{i}',fontsize=10)
cfg=json.loads((root/'config.json').read_text()); tip=np.array(origins[-1])*1000; tip[2]-=1000*cfg['reference']['pen_length_m'];
ax.plot([origins[-1][0]*1000,tip[0]],[origins[-1][1]*1000,tip[1]],[origins[-1][2]*1000,tip[2]],color='#282828',linewidth=3)
ax.scatter(*tip,color='#e23434',s=30); ax.text(*tip,'  TCP',color='#e23434')
points=np.concatenate(whole); lo=points.min(0); hi=points.max(0); mid=(lo+hi)/2; span=max(hi-lo)
ax.set_xlim(mid[0]-span*.55,mid[0]+span*.55); ax.set_ylim(mid[1]-span*.55,mid[1]+span*.55); ax.set_zlim(0,span*.8)
ax.set_box_aspect((1,1,.8)); ax.view_init(elev=25,azim=-55)
ax.set_xlabel('X (mm)'); ax.set_ylabel('Y (mm)'); ax.set_zlabel('Z (mm)')
ax.set_title('HPMR SCARA RRP | Offline '+info['mesh_quality']+' CAD preview',fontweight='bold')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=c,label=g.title()) for c,g in zip(colors,['base','link 1','link 2','link 3'])],loc='upper left')
fig.tight_layout(); fig.savefig(root/'preview.png',dpi=160,bbox_inches='tight'); print('Saved preview.png')
