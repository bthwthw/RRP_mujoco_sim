"""Build the MJCF and CAD-derived assets from the supplied AP203 assembly.

Proxy mode creates per-solid bounding-box meshes; exact mode uses CadQuery to
tessellate the original B-reps. The original assembly placements, not the
independently exported link file origins, determine the initial robot pose.
"""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
import json
import re
import struct
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
GROUPS = ('base', 'link1', 'link2', 'link3')


def refs(s):
    return [int(x) for x in re.findall(r'#(\d+)', s)]


class StepAssembly:
    def __init__(self, path):
        self.text = Path(path).read_text(encoding='ascii', errors='strict')
        self.header = self.text.split('DATA;', 1)[0]
        self.e = {int(m[1]): ' '.join(m[2].split()) for m in re.finditer(r'#(\d+)\s*=\s*(.*?);', self.text, re.S)}
        e = self.e
        products = {k: re.search("'([^']*)'", v).group(1) for k, v in e.items() if v.startswith('PRODUCT (')}
        self.pd = {k: products[refs(e[refs(v)[0]])[-1]] for k, v in e.items() if v.startswith('PRODUCT_DEFINITION (')}
        self.children = defaultdict(list)
        used = set()
        for k, v in e.items():
            if v.startswith('NEXT_ASSEMBLY_USAGE_OCCURRENCE'):
                a, b = refs(v)
                self.children[a].append((b, k))
                used.add(b)
        self.roots = set(self.pd) - used
        pds = {k: refs(v)[0] for k, v in e.items() if v.startswith('PRODUCT_DEFINITION_SHAPE')}
        self.transforms = {}
        for _, v in e.items():
            if v.startswith('CONTEXT_DEPENDENT_SHAPE_REPRESENTATION'):
                r, p = refs(v)
                ts = [x for x in refs(e[r]) if e[x].startswith('ITEM_DEFINED_TRANSFORMATION')]
                if ts:
                    self.transforms[pds[p]] = refs(e[ts[0]])
        self.rep = {refs(v)[-1]: (k, re.search("'([^']*)'", v).group(1)) for k, v in e.items() if v.startswith('SHAPE_REPRESENTATION (')}
        self.geoms = {}
        for k, v in e.items():
            if v.startswith('ADVANCED_BREP_SHAPE_REPRESENTATION ('):
                r = refs(v)
                repid, name = self.rep[r[-1]]
                solids = [x for x in r[:-1] if e[x].startswith('MANIFOLD_SOLID_BREP')]
                self.geoms[name] = (repid, k, solids)

    def xyz(self, k):
        return np.array([float(x) for x in re.search(r'\(\s*([-+\d.Ee, ]+)\s*\)', self.e[k]).group(1).split(',')])

    def place(self, k):
        p, z, x = [self.xyz(i) for i in refs(self.e[k])]
        z /= np.linalg.norm(z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        t = np.eye(4)
        t[:3, :3] = np.column_stack((x, y, z))
        t[:3, 3] = p
        return t

    def leaves(self):
        def descend(k, t, path, names):
            if not self.children[k]:
                yield self.pd[k], t, path, names
            for b, o in sorted(self.children[k], key=lambda item: item[1]):
                f, g = self.transforms[o]
                yield from descend(b, t @ self.place(f) @ np.linalg.inv(self.place(g)), path + (o,), names + (self.pd[b],))
        for root in self.roots:
            yield from descend(root, np.eye(4), (), ())

    def closure(self, ids):
        stack = list(ids)
        done = set()
        while stack:
            k = stack.pop()
            if k not in done:
                done.add(k)
                stack.extend(refs(self.e[k]))
        return done

    def solid_points(self, solid):
        # Include complete circles for conservative proxy extents, including
        # cylindrical parts whose STEP topological vertices alone are sparse.
        pts, cyl, circles = [], [], []
        for k in self.closure([solid]):
            v = self.e[k]
            if v.startswith('VERTEX_POINT'):
                pts.append(self.xyz(refs(v)[0]))
            elif v.startswith('CIRCLE (') or v.startswith('CYLINDRICAL_SURFACE ('):
                radius = float(v.rsplit(',', 1)[1].split(')')[0])
                pose = self.place(refs(v)[0])
                if v.startswith('CIRCLE ('):
                    circles.append((radius, pose))
                else:
                    cyl.append((radius, pose))
        # A circular *arc* in CAD may have a remote center and enormous radius.
        # Never extend a proxy to the full circle in that case. Only sample
        # circles consistent with the measured size of the solid's vertices.
        span = np.ptp(np.asarray(pts), axis=0).max()
        a = np.arange(32) * (2 * np.pi / 32)
        for radius, pose in circles:
            if radius <= 0.6 * span:
                pts.extend(pose[:3, 3] + radius * (np.cos(a)[:, None] * pose[:3, 0] + np.sin(a)[:, None] * pose[:3, 1]))
        return np.asarray(pts), cyl

    def write_part_step(self, name, output):
        # Extract a standalone original-coordinate part representation, rather
        # than reusing a different pose of the split assembly.
        rep, brep, _ = self.geoms[name]
        seeds = [rep, brep]
        for k, v in self.e.items():
            if v.startswith('SHAPE_DEFINITION_REPRESENTATION (') and refs(v)[-1] == rep:
                seeds.append(k)
            elif v.startswith('SHAPE_REPRESENTATION_RELATIONSHIP (') and set(refs(v)) == {rep, brep}:
                seeds.append(k)
        ids = self.closure(seeds)
        for k, v in self.e.items():
            if v.startswith('APPLICATION_PROTOCOL_DEFINITION (') and refs(v)[-1] in ids:
                ids.update(self.closure([k]))
        output.write_text(self.header + 'DATA;\n' + '\n'.join(f'#{k} = {self.e[k]};' for k in sorted(ids)) + '\nENDSEC;\nEND-ISO-10303-21;\n', encoding='ascii')


def split_groups(asm):
    leaves = list(asm.leaves())
    pairs = sorted({path[0] for _, _, path, names in leaves if names[0] == 'Assem2'})
    if len(pairs) != 2:
        raise ValueError('Expected two bearing/shaft assemblies in the supplied final.STEP')
    result = {g: [] for g in GROUPS}
    for name, t, path, names in leaves:
        if names[0] in ('Assem1', 'Assem3'):
            group = 'base'
        elif names[0] == 'Assem4':
            group = 'link1'
        elif names[0] == 'Assem2':
            i = pairs.index(path[0])
            group = GROUPS[i + (name in ('truc', 'puly'))]
        elif names[0] == 'Assem5':
            group = 'link2' if name == 'Part2_new' else 'link3'
        else:
            raise ValueError(f'Unexpected CAD assembly: {names}')
        result[group].append((name, t, path))
    return result


def transform_points(points, t):
    return points @ t[:3, :3].T + t[:3, 3]


def box_triangles(lo, hi):
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v[f]


def write_stl(path, tris):
    tris = np.asarray(tris, dtype=np.float32)
    v = tris.astype(np.float64)
    area2 = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    valid = area2 > 1e-12
    print(f"{path.name}: removed {np.sum(~valid)} invalid triangles")
    tris = tris[valid]
    
    with path.open('wb') as f:
        f.write(b'HPMR CAD proxy or exact mesh'.ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for tri in tris:
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if np.linalg.norm(n) > 0:
                n /= np.linalg.norm(n)
            f.write(struct.pack('<12fH', *n, *tri.ravel(), 0))


def fmt(x):
    return ' '.join(f'{float(v):.9g}' for v in np.atleast_1d(x))


def build(config, exact=False):
    cad_source = ROOT / config['cad']['source']
    asm = StepAssembly(cad_source)
    groups = split_groups(asm)
    for group, parts in groups.items():
        exported = StepAssembly(cad_source.parent / (group + '.STEP'))
        actual = Counter(n for n, *_ in parts)
        expected = Counter(n for n, *_ in exported.leaves())
        if actual != expected:
            raise ValueError(f'{group}: parts do not match the split STEP. {actual - expected}, {expected - actual}')
    # Physical RRP assignment: the DC motor, pinion and guide mounts for
    # joint 3 rotate with link2. Only the rack/shaft and pen holder translate.
    moving_slide = {'cremallera1.ipt', 'SR0.5-100.ipt', 'union.ipt'}
    old_link3 = groups['link3']
    groups['link2'].extend(p for p in old_link3 if p[0] not in moving_slide)
    groups['link3'] = [p for p in old_link3 if p[0] in moving_slide]
    if {p[0] for p in groups['link3']} != moving_slide:
        raise ValueError('Missing expected prismatic slide parts')
    local_geo = {name: [asm.solid_points(s) for s in geom[2]] for name, geom in asm.geoms.items()}
    def shaft(group):
        name, t, _ = next(p for p in groups[group] if p[0] == 'truc')
        _, cylinder = max((c for _, cylinders in local_geo[name] for c in cylinders), key=lambda c: c[0])
        return (t @ cylinder)[:3, 3], (t @ cylinder)[:3, 2]
    j1, axis1 = shaft('link1')
    j2, axis2 = shaft('link2')
    base_name, base_t, _ = next(p for p in groups['base'] if p[0] == 'base.ipt')
    base_points = np.concatenate([transform_points(p, base_t) for p, _ in local_geo[base_name]])
    # CAD +Y is up. Set world +X along J1 -> J2 and +Z along J1's axis.
    z = axis1 / np.linalg.norm(axis1)
    if z[1] < 0:
        z = -z
    x = j2 - j1; x -= np.dot(x, z)*z; x /= np.linalg.norm(x)
    y = np.cross(z, x)
    frame = np.column_stack((x, y, z))
    origin = j1 + (np.min(base_points @ z) - j1 @ z) * z
    def world(pts):
        return (np.asarray(pts) - origin) @ frame / 1000.0
    j1w, j2w = world(j1), world(j2)
    # Provisional pen attachment from the bottom face of the existing union.
    n, t, _ = next(p for p in groups['link3'] if p[0] == 'union.ipt')
    union = world(np.concatenate([transform_points(p, t) for p, _ in local_geo[n]]))
    mount = (union.min(0) + union.max(0)) / 2; mount[2] = union[:, 2].min()
    mount += np.asarray(config['reference']['pen_mount_offset_m'])
    j3w = mount.copy()  # A slide's axis is independent of its lateral origin.
    origins = dict(zip(GROUPS, [np.zeros(3), j1w, j2w, j3w]))
    # CAD mesh vertices stay relative to the original mount. Rebase only the
    # slide body at the selected raised endpoint, positive q3 downward.
    limits = config['joint3'].get('geometry_limits', {})
    q3_zero_shift = 0.0
    q3_limit_info = None
    if limits.get('enabled', False):
        rack_zero = limits['pinion_axis_z_m'] - limits['rack_top_z_m']
        top_stop_shift = limits['stop_plane_z_m'] - limits['holder_top_z_m']
        mechanical_stroke = top_stop_shift - rack_zero
        engagement_stroke = limits['rack_top_z_m'] - limits['rack_bottom_z_m']
        lower, upper = limits['selected_upward_range_from_rack_zero_m']
        if not (0 <= lower < upper <= min(mechanical_stroke, engagement_stroke)):
            raise ValueError('Selected q3 limits exceed the CAD center-engagement/mechanical envelope')
        q3_zero_shift = rack_zero + upper
        config['joint3']['range'] = [0.0, upper-lower]
        config['joint3']['axis'] = [0,0,-1]
        q3_limit_info = dict(limits, rack_zero_shift_from_cad_m=rack_zero,
                             zero_shift_from_cad_m=q3_zero_shift,
                             upper_stop_shift_from_cad_m=top_stop_shift,
                             mechanical_range_from_rack_zero_up_m=[0.0, mechanical_stroke],
                             rack_center_engagement_range_from_rack_zero_up_m=[0.0, engagement_stroke],
                             operating_range_m=[0.0, upper-lower],
                             note='User-selected operating limits from visual inspection; q3=0 at raised endpoint and positive down. Full CAD mechanical range is reference only.')
    q3_zero_origin = j3w + np.array([0.0, 0.0, q3_zero_shift])
    pen_length = config['reference']['pen_length_m']
    if config['reference'].get('align_pen_tip_to_drawing_plane_at_q3_max', False):
        pen_length = float(q3_zero_origin[2] - config['joint3']['range'][1] - config['reference']['drawing_plane_z_m'])
        if pen_length <= 0: raise ValueError('Pen cannot reach the specified drawing plane at the lower endpoint.')


    exact_tris = {}
    if exact:
        try:
            import cadquery as cq
        except ImportError as e:
            raise SystemExit('Exact mode requires CadQuery: python -m pip install cadquery') from e
        with tempfile.TemporaryDirectory() as temp:
            for i, name in enumerate(sorted(asm.geoms)):
                part = Path(temp) / f'part_{i}.step'
                asm.write_part_step(name, part)
                shapes = cq.importers.importStep(str(part)).objects
                if not shapes:
                    raise ValueError(f'No shape loaded for {name}')
                ts = []
                for shape in shapes:
                    vertices, triangles = shape.tessellate(config['cad']['linear_deflection_mm'], config['cad']['angular_deflection_rad'])
                    v = np.asarray([p.toTuple() for p in vertices]); ts.append(v[np.asarray(triangles)])
                exact_tris[name] = np.concatenate(ts)
    assets = ROOT / 'assets'; assets.mkdir(exist_ok=True)
    quality = 'exact' if exact else 'proxy'
    extents = {}
    for group in GROUPS:
        tris = []
        for name, t, _ in groups[group]:
            if exact:
                source = [exact_tris[name]]
            else:
                source = [box_triangles(pts.min(0), pts.max(0)) for pts, _ in local_geo[name]]
            for tri in source:
                v = world(transform_points(tri.reshape(-1, 3), t)).reshape(-1, 3, 3) - origins[group]
                tris.append(v)
        triangles = np.concatenate(tris)
        write_stl(assets / f'{group}.stl', triangles)
        extents[group] = [triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))]

    info = {'mesh_quality': quality, 'part_counts': {g: len(groups[g]) for g in GROUPS},
            'part_names': {g: [p[0] for p in groups[g]] for g in GROUPS},
            'cad_to_world_origin_mm': origin.tolist(), 'cad_to_world_axes_columns': frame.tolist(),
            'joint1_axis_cad': axis1.tolist(), 'joint2_axis_cad': axis2.tolist(),
            'joint1_xyz_m': j1w.tolist(), 'joint2_xyz_m': j2w.tolist(), 'joint3_reference_xyz_m': q3_zero_origin.tolist(), 'joint3_cad_reference_xyz_m': j3w.tolist(),
            'q3_geometry_limits': q3_limit_info, 'pen_length_m': pen_length,
            'L1_axis_distance_m': float(np.linalg.norm((j2w-j1w)[:2])),
            'L2_to_provisional_pen_mount_m': float(np.linalg.norm((mount-j2w)[:2])),
            'provisional_pen_mount_xyz_m': mount.tolist(), 'joint3_origin_note': 'q3=0 at user-selected raised endpoint; q3 positive downward',
            'mesh_source': 'final.STEP; original export groups verified, then joint3 fixed motor/guide parts reassigned to link2'}
    (ROOT / 'cad_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')

    root = ET.Element('mujoco', model='HPMR SCARA RRP')
    ET.SubElement(root, 'compiler', angle='radian', meshdir='assets')
    ET.SubElement(root, 'option', timestep=str(config['simulation']['timestep_s']), gravity=fmt(config['simulation']['gravity_m_s2']), integrator='implicitfast')
    visual = ET.SubElement(root, 'visual'); ET.SubElement(visual, 'headlight', diffuse='0.8 0.8 0.8', ambient='0.3 0.3 0.3')
    asset = ET.SubElement(root, 'asset')
    for g in GROUPS:
        ET.SubElement(asset, 'mesh', name=g, file=f'{g}.stl')
    worldbody = ET.SubElement(root, 'worldbody')
    ET.SubElement(worldbody, 'light', pos='0.2 -0.3 0.6', dir='0 0 -1', directional='true')
    ET.SubElement(worldbody, 'geom', name='drawing_plane', type='plane', size='0.4 0.4 0.01', pos=fmt([0, 0, config['reference']['drawing_plane_z_m']]), rgba='0.92 0.92 0.92 1')
    base = ET.SubElement(worldbody, 'body', name='base')
    colors = ['0.35 0.39 0.43 1', '0.22 0.50 0.72 1', '0.35 0.66 0.65 1', '0.85 0.58 0.28 1']
    def geom(body, group, color):
        enabled = config['simulation']['enable_robot_collision']
        ET.SubElement(body, 'geom', name=group+'_visual', type='mesh', mesh=group, rgba=color, contype='1' if enabled else '0', conaffinity='1' if enabled else '0', mass='0')
    geom(base, 'base', colors[0]); parent = base
    actuator = ET.SubElement(root, 'actuator')
    qhome = []
    for i in range(1, 4):
        g = f'link{i}'; name = f'joint{i}'; j = config[name]
        parent_origin = origins[GROUPS[i-1]]
        body_pos = origins[g] - parent_origin
        if i == 3: body_pos = body_pos + np.array([0.0,0.0,q3_zero_shift])
        body = ET.SubElement(parent, 'body', name=g, pos=fmt(body_pos), gravcomp=str(j.get('gravity_compensation', 0.0)))
        lo, hi = extents[g]; span = np.maximum(hi - lo, 0.003); mass = j['mass_kg']
        com = j['com_m'] if j['com_m'] is not None else ((lo + hi)/2)
        inertia = j['diaginertia_kg_m2'] if j['diaginertia_kg_m2'] is not None else mass / 12 * np.array([span[1]**2+span[2]**2, span[0]**2+span[2]**2, span[0]**2+span[1]**2])
        ET.SubElement(body, 'inertial', pos=fmt(com), mass=str(mass), diaginertia=fmt(inertia))
        ET.SubElement(body, 'joint', name=name, type='hinge' if i<3 else 'slide', axis='0 0 1' if i<3 else fmt(j.get('axis', [0,0,-1])), limited='true', range=fmt(j['range']), damping=str(j['damping']), frictionloss=str(j['frictionloss']))
        geom(body, g, colors[i]); qhome.append(j['home']); parent = body
        ET.SubElement(actuator, 'position', name='q'+str(i)+'_target', joint=name, kp=str(j['kp']), kv=str(j.get('kv', 0.0)), timeconst=str(j.get('target_filter_s', 0.0)), ctrllimited='true', ctrlrange=fmt(j['range']), forcelimited='true', forcerange=fmt([-j['forcelimit'], j['forcelimit']]))
    length = pen_length; radius = config['reference']['pen_radius_m']
    if config['reference']['pen_enabled']:
        ET.SubElement(parent, 'geom', name='pen', type='cylinder', size=fmt([radius, length/2]), pos=fmt([0,0,-length/2]), rgba='0.13 0.13 0.16 1', contype='0', conaffinity='0', mass='0')
    ET.SubElement(parent, 'site', name='pen_tcp', type='sphere', size='0.0025', pos=fmt([0,0,-length]), rgba='1 0.1 0.1 1')
    sensors = ET.SubElement(root, 'sensor')
    for i in range(1,4):
        ET.SubElement(sensors, 'jointpos', name=f'q{i}_pos', joint=f'joint{i}')
        ET.SubElement(sensors, 'jointvel', name=f'q{i}_vel', joint=f'joint{i}')
    ET.SubElement(sensors, 'framepos', name='tcp_position', objtype='site', objname='pen_tcp')
    keys = ET.SubElement(root, 'keyframe')
    keyattrs = dict(name='home', qpos=fmt(qhome), ctrl=fmt(qhome))
    acthome = [config[f'joint{i}']['home'] for i in range(1,4) if config[f'joint{i}'].get('target_filter_s', 0.0) > 0]
    if acthome: keyattrs['act'] = fmt(acthome)
    ET.SubElement(keys, 'key', **keyattrs)
    if q3_limit_info is not None:
        upper = qhome.copy(); upper[2] = config['joint3']['range'][1]
        upperattrs = dict(name='q3_max_down', qpos=fmt(upper), ctrl=fmt(upper))
        upperact = [upper[i-1] for i in range(1,4) if config[f'joint{i}'].get('target_filter_s', 0.0) > 0]
        if upperact: upperattrs['act'] = fmt(upperact)
        ET.SubElement(keys, 'key', **upperattrs)

    ET.indent(root, space='  ')
    ET.ElementTree(root).write(ROOT / 'robot.xml', encoding='utf-8', xml_declaration=True)
    print(f'Built robot.xml and {quality} meshes. CAD groups: {info["part_counts"]}')
    print('J1/J2 CAD-derived horizontal distance:', round(info['L1_axis_distance_m']*1000,3), 'mm')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--exact', action='store_true', help='Tessellate original STEP solids using CadQuery')
    mode.add_argument('--proxy', action='store_true', help='Use conservative box proxies without CadQuery')
    args = parser.parse_args()
    config = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
    build(config, args.exact or (not args.proxy and config['cad']['mesh_quality'] == 'exact'))
