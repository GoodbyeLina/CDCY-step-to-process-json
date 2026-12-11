"""Whole bore assemblies. Geometry only; uncertain topology always abstains."""
from collections import Counter
import math

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeCone
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN
from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
from extract_step import mapped, xyz
from step_features import canonical_axis, close, components, dot, norm, sub, _open_end
from aagnet.compound import assert_void, describe_group, coaxial
from aagnet.edge_finishing import GeometryIndex

BORE_TYPES = {'multi_step_through_hole', 'multi_step_flat_bottom_blind_hole',
              'stepped_drill_point_blind_hole', 'countersunk_through_hole',
              'countersunk_blind_hole', 'intersecting_hole_network'}


def measure(shape, volume=False):
    p = GProp_GProps()
    if volume:
        BRepGProp.VolumeProperties_s(shape, p)
    else:
        BRepGProp.SurfaceProperties_s(shape, p)
    return abs(p.Mass())


def point(g, t):
    return [g['axis_point'][j] + t*g['axis_direction'][j] for j in range(3)]


def cylinder_tool(g):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*point(g, g['lo'])),
        gp_Dir(*g['axis_direction'])), g['radius'], g['hi']-g['lo']).Shape()


def cone_group(index, ids):
    first = index.surfaces[ids[0]].Cone()
    p, d = canonical_axis(xyz(first.Location()), xyz(first.Axis().Direction()))
    samples = []
    for i in ids:
        s = index.surfaces[i]; c = s.Cone()
        q, e = canonical_axis(xyz(c.Location()), xyz(c.Axis().Direction()))
        if (norm(sub(p, q)) > 1e-5 or norm(sub(d, e)) > 1e-8 or
                norm(sub(xyz(c.Apex()), xyz(first.Apex()))) > 1e-5 or
                not close(abs(c.SemiAngle()), abs(first.SemiAngle()))):
            raise ValueError('Cone patches disagree')
        index.material(i)
        u = (s.FirstUParameter()+s.LastUParameter())/2
        for v in (s.FirstVParameter(), s.LastVParameter()):
            q = xyz(s.Value(u, v)); t = dot(q, d)
            samples.append((t, norm(sub(q, point({'axis_point':p, 'axis_direction':d}, t)))))
    lo, hi = min(t for t, r in samples), max(t for t, r in samples)
    r0 = next(r for t, r in samples if close(t, lo))
    r1 = next(r for t, r in samples if close(t, hi))
    expected = math.pi*(r0+r1)*math.hypot(hi-lo, r1-r0)
    if hi-lo < 1e-5 or not close(sum(index.records[i]['area_mm2'] for i in ids), expected, max(1e-5, expected*1e-7)):
        raise ValueError('Cone is not a complete circular frustum or tip')
    return {'ids':ids, 'axis_point':p, 'axis_direction':d, 'lo':lo, 'hi':hi,
            'r0':r0, 'r1':r1, 'angle_deg':2*abs(first.SemiAngle())*180/math.pi}


def discover(data, shape, cylinder_groups, excluded=()):
    index = GeometryIndex(data, shape); records = index.records
    excluded = set(excluded); rejected = Counter(); found = []
    groups = []
    for ids in cylinder_groups:
        if set(ids) & excluded:
            continue
        g = describe_group(ids, records)
        ts = [dot(q, g['axis_direction']) for i in ids for q in records[i]['geometry']['axial_endpoints_mm']]
        g.update(lo=min(ts), hi=max(ts)); groups.append(g)
    neighbors = index.neighbors
    cones = {i for i, f in records.items() if f['surface_type']=='Cone' and i not in excluded}
    conical = []
    for ids in components(cones, neighbors, lambda a,b:index.key(a)==index.key(b)):
        try:
            conical.append(cone_group(index, ids))
        except (ValueError, RuntimeError):
            rejected['incomplete_or_unsupported_cone'] += 1

    # Edges in this graph are exact annular shoulders or whole conical transitions.
    links = {}; shoulders = {}
    for a, ga in enumerate(groups):
        links[a] = set()
        for b in range(a):
            gb = groups[b]
            if not (ga['complete'] and gb['complete'] and coaxial(ga, gb)) or close(ga['radius'], gb['radius']):
                continue
            joints = []
            for i in {j for k in ga['ids'] for j in neighbors[k]} & {j for k in gb['ids'] for j in neighbors[k]}:
                f = records[i]
                if f['surface_type']!='Plane' or i in excluded:
                    continue
                t = dot(f['geometry']['point_mm'], ga['axis_direction'])
                expected = math.pi*abs(ga['radius']**2-gb['radius']**2)
                if (abs(dot(f['geometry']['surface_normal'], ga['axis_direction'])) > 1-1e-8 and
                        close(max(ga['lo'], gb['lo']), min(ga['hi'], gb['hi'])) and
                        close(t, max(ga['lo'], gb['lo'])) and
                        close(f['area_mm2'], expected, max(1e-5, expected*1e-7)) and
                        norm(sub(f['centroid_mm'], point(ga, t))) < 1e-5 and
                        neighbors[i] == set(ga['ids']+gb['ids'])):
                    joints.append(i)
            if len(joints)==1:
                links[a].add(b); links[b].add(a); shoulders[frozenset((a,b))] = joints[0]

    for chain in components(set(range(len(groups))), links):
        gs = [groups[k] for k in chain]
        if not all(g['complete'] for g in gs) or any(len(links[k])>2 for k in chain):
            continue
        owned = {i for g in gs for i in g['ids']}
        floors = [v for pair,v in shoulders.items() if pair.issubset(chain)]
        owned.update(floors); used_cones = []; ends = []; caps = []
        try:
            for k in chain:
                g = groups[k]
                for t in (g['lo'], g['hi']):
                    if any(close(dot(records[shoulders[frozenset((k,j))]]['geometry']['point_mm'],g['axis_direction']),t) for j in links[k]):
                        continue
                    attached = [c for c in conical if coaxial(g,c) and
                        any(neighbors[i] & set(c['ids']) for i in g['ids']) and
                        ((close(c['lo'],t) and close(c['r0'],g['radius'])) or
                         (close(c['hi'],t) and close(c['r1'],g['radius'])))]
                    if attached:
                        if len(attached)!=1:
                            raise ValueError('Ambiguous conical endpoint')
                        c = attached[0]; far, rfar = (c['hi'],c['r1']) if close(c['lo'],t) else (c['lo'],c['r0'])
                        if min(c['lo'],c['hi']) < g['hi']-1e-5 and max(c['lo'],c['hi']) > g['lo']+1e-5:
                            raise ValueError('Cone overlaps axial cylinder range')
                        if rfar < 1e-5:
                            if any(neighbors[i]-set(g['ids']+c['ids']) for i in c['ids']):
                                raise ValueError('Tip has additional connections')
                            probe = point(g, far+(1 if far>t else -1)*1e-4)
                            if BRepClass3d_SolidClassifier(shape,gp_Pnt(*probe),1e-7).State()!=TopAbs_IN:
                                raise ValueError('Tip not closed by material')
                            end = 'drill_point'
                        else:
                            if rfar <= g['radius']+1e-5:
                                raise ValueError('Mouth cone must widen outwards')
                            _open_end(data,shape,c['ids'],point(g,far),rfar,g['axis_direction'])
                            if any(neighbors[i]-set(g['ids']+c['ids'])-
                                   {j for j,f in records.items() if f['surface_type']=='Plane'} for i in c['ids']):
                                raise ValueError('Cone has unsupported side connections')
                            end = 'countersunk_open'
                        used_cones.append(c); owned.update(c['ids'])
                        ends.append({'kind':end,'center_mm':point(g,far),'radius_mm':rfar,'cone':c})
                        continue
                    # A flat cap must be an exclusive full disk, never a shared stock plane.
                    disks = [j for i in g['ids'] for j in neighbors[i] if records[j]['surface_type']=='Plane' and
                        close(dot(records[j]['geometry']['point_mm'],g['axis_direction']),t) and
                        abs(dot(records[j]['geometry']['surface_normal'],g['axis_direction']))>1-1e-8 and
                        close(records[j]['area_mm2'],math.pi*g['radius']**2) and neighbors[j]==set(g['ids']) and
                        norm(sub(records[j]['centroid_mm'],point(g,t)))<1e-5]
                    if disks:
                        if len(set(disks))!=1:
                            raise ValueError('Ambiguous cap')
                        cap = disks[0]; index.material(cap); owned.add(cap); caps.append(cap)
                        ends.append({'kind':'flat_bottom','center_mm':point(g,t),'radius_mm':g['radius']})
                    else:
                        _open_end(data,shape,g['ids'],point(g,t),g['radius'],g['axis_direction'])
                        ends.append({'kind':'open','center_mm':point(g,t),'radius_mm':g['radius']})
            if len(ends)!=2 or not any(e['kind'] in ('open','countersunk_open') for e in ends):
                raise ValueError('Assembly must have two endpoints and a verified mouth')
            types = {e['kind'] for e in ends}
            if len(gs)>1 and 'drill_point' in types:
                kind = 'stepped_drill_point_blind_hole'
            elif 'countersunk_open' in types:
                kind = 'countersunk_blind_hole' if types & {'flat_bottom','drill_point'} else 'countersunk_through_hole'
            elif len(gs)>1 and 'flat_bottom' in types:
                kind = 'multi_step_flat_bottom_blind_hole'
            elif len(gs)>2 and types=={'open'}:
                kind = 'multi_step_through_hole'
            else:
                continue # Existing, frozen validators own simple and two-stage through bores.
            for g in gs:
                assert_void(shape,cylinder_tool(g),math.pi*g['radius']**2*(g['hi']-g['lo']))
                for i in g['ids']:
                    index.material(i)
            for c in used_cones:
                tool = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*point(c,c['lo'])),gp_Dir(*c['axis_direction'])),
                    c['r0'],c['r1'],c['hi']-c['lo']).Shape()
                assert_void(shape,tool,math.pi*(c['hi']-c['lo'])*(c['r0']**2+c['r1']**2+c['r0']*c['r1'])/3)
            depths = [dot(e['center_mm'],gs[0]['axis_direction']) for e in ends]
            dimensions = {'axis_point_mm':gs[0]['axis_point'],'axis_direction':gs[0]['axis_direction'],
                'segments':[{'diameter_mm':2*g['radius'],'length_mm':g['hi']-g['lo'],
                             'axial_range_mm':[g['lo'],g['hi']],'face_ids':g['ids']} for g in sorted(gs,key=lambda x:x['lo'])],
                'ends':[{k:v for k,v in e.items() if k!='cone'} for e in ends],
                'cones':[{'face_ids':c['ids'],'diameters_mm':[2*c['r0'],2*c['r1']],
                          'axial_length_mm':c['hi']-c['lo'],'included_angle_deg':c['angle_deg']} for c in used_cones],
                'total_axial_depth_mm':abs(depths[1]-depths[0]),'dimensions_source':'computed_from_geometry',
                'semantic_scope':'Nominal bore geometry only; countersink fastener purpose versus edge-breaking intent, machining history and design tolerances are not inferred.'}
            found.append({'type':kind,'face_ids':sorted(owned),'context_face_ids':[], 'geometry':dimensions,
                'component_roles':{'cylindrical_walls':sorted(i for g in gs for i in g['ids']),
                                   'shoulders':sorted(floors),'conical_faces':sorted(i for c in used_cones for i in c['ids']),
                                   'flat_bottom':caps}})
        except (ValueError, RuntimeError) as error:
            rejected[str(error)] += 1

    # Crossing holes: each cut wall must equal its nominal cylinder minus the
    # other holes. Volume-only emptiness is insufficient (could be an open notch).
    taken = excluded | {i for f in found for i in f['face_ids']}
    candidates = []
    for g in groups:
        if set(g['ids']) & taken:continue
        match=next((c for c in candidates if coaxial(c,g) and close(c['radius'],g['radius'])),None)
        if match is None:
            candidates.append(dict(g,ids=list(g['ids'])))
        else:
            # The crossing bore can divide one cylinder into disconnected walls.
            # Reassembly is allowed only here; the full void and missing-wall
            # boolean checks below must explain every gap.
            match['ids'].extend(g['ids']);match['lo']=min(match['lo'],g['lo']);match['hi']=max(match['hi'],g['hi'])
    crossing = {k:set() for k in range(len(candidates))}
    for a, ga in enumerate(candidates):
        for b in range(a):
            gb = candidates[b]
            if abs(dot(ga['axis_direction'],gb['axis_direction']))>1-1e-8:
                continue
            if not any(neighbors[i] & set(gb['ids']) for i in ga['ids']):
                continue
            common = BRepAlgoAPI_Common(cylinder_tool(ga),cylinder_tool(gb))
            if common.IsDone() and measure(common.Shape(),True)>1e-6:
                crossing[a].add(b); crossing[b].add(a)
    for network in components(set(crossing),crossing):
        if len(network)<2:
            continue
        gs = [candidates[k] for k in network]; tools = [cylinder_tool(g) for g in gs]
        try:
            openings=[]
            for k,g in enumerate(gs):
                assert_void(shape,tools[k],math.pi*g['radius']**2*(g['hi']-g['lo']))
                # A spanning through cylinder is required for this first intersection rule.
                for t in (g['lo'],g['hi']):
                    _open_end(data,shape,g['ids'],point(g,t),g['radius'],g['axis_direction'])
                openings.append([point(g,g['lo']),point(g,g['hi'])])
                lateral = next(f for f in _faces(tools[k]) if _is_cylinder(f))
                expected=lateral
                for j,tool in enumerate(tools):
                    if j==k:continue
                    cut=BRepAlgoAPI_Cut(expected,tool)
                    if not cut.IsDone():raise ValueError('Crossing wall subtraction failed')
                    expected=cut.Shape()
                area=sum(records[i]['area_mm2'] for i in g['ids'])
                if not close(measure(expected),area,max(1e-5,area*2e-6)):
                    raise ValueError('Incomplete wall not explained exclusively by intersecting bores')
                for i in g['ids']:index.material(i)
            ids=sorted(i for g in gs for i in g['ids'])
            found.append({'type':'intersecting_hole_network','face_ids':ids,'context_face_ids':[],
                'geometry':{'bores':[{'axis_point_mm':g['axis_point'],'axis_direction':g['axis_direction'],
                    'diameter_mm':2*g['radius'],'axial_span_mm':g['hi']-g['lo'], 'face_ids':g['ids'],
                    'mouth_centers_mm':openings[k]} for k,g in enumerate(gs)],
                    'dimensions_source':'computed_from_geometry','scope':'Intersecting full through bores; blind branches remain reviewable.'},
                'component_roles':{f'bore_{k+1}_wall':g['ids'] for k,g in enumerate(gs)}})
        except (ValueError,RuntimeError) as error:
            rejected[str(error)]+=1
    counts=Counter(i for c in found for i in c['face_ids'])
    ambiguous={i for i,n in counts.items() if n>1}
    accepted=[c for c in found if not set(c['face_ids']) & ambiguous]
    return accepted, {'accepted_counts':dict(Counter(c['type'] for c in accepted)),
        'rejected_reason_counts':dict(rejected),'reference_labels_used':False,
        'ambiguous_owned_face_ids':sorted(ambiguous)}


def _faces(shape):
    from OCP.TopoDS import TopoDS
    fm=mapped(shape,TopAbs_FACE)
    return [TopoDS.Face_s(fm.FindKey(i)) for i in range(1,fm.Extent()+1)]


def _is_cylinder(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    return BRepAdaptor_Surface(face).GetType().name=='GeomAbs_Cylinder'
