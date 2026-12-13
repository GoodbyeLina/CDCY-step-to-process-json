"""Recognize the complete outer wall of a uniform analytic plate."""
from collections import Counter
from math import isclose

from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE
from OCP.TopoDS import TopoDS

from aagnet.edge_finishing import GeometryIndex
from aagnet.prismatic import normal
from extract_step import mapped
from step_features import close, dot, norm, sub


def _ends(index):
    """Require two uniquely dominant caps. Do not pick an axis for a cube."""
    faces = sorted(index.records, key=lambda i: -index.records[i]['area_mm2'])
    if len(faces) < 3:
        raise ValueError('Missing plate faces')
    a, b, third = faces[:3]
    fa, fb = index.records[a], index.records[b]
    if (fa['surface_type'] != 'Plane' or fb['surface_type'] != 'Plane'
            or not close(fa['area_mm2'], fb['area_mm2'])
            or close(fb['area_mm2'], index.records[third]['area_mm2'])):
        raise ValueError('No unique pair of dominant equal-area planes')
    axis = normal(index, a)
    if dot(axis, normal(index, b)) > -1 + 1e-9:
        raise ValueError('Cap normals are not opposite')
    if axis[max(range(3), key=lambda k: abs(axis[k]))] < 0:
        a, b = b, a
        axis = normal(index, a)
    thickness = dot(sub(index.records[a]['centroid_mm'], index.records[b]['centroid_mm']), axis)
    if thickness <= 1e-5 or not isclose(
            thickness * fa['area_mm2'], index.data['overall']['signed_volume_mm3'],
            rel_tol=1e-7, abs_tol=1e-6):
        raise ValueError('Cap area times separation disagrees with volume')
    return a, b, axis, thickness


def _loops(index, edges, cap):
    """Collect ordered wall/edge pairs independently on both caps."""
    face = index.faces[cap]
    outer = BRepTools.OuterWire_s(face)
    wires = mapped(face, TopAbs_WIRE)
    loops = {}
    for n in range(1, wires.Extent() + 1):
        wire = TopoDS.Wire_s(wires.FindKey(n))
        explorer = BRepTools_WireExplorer(wire, face)
        pairs = {}
        while explorer.More():
            eid = edges.FindIndex(explorer.Current())
            adj = set(index.edges[eid]['face_ids']) - {cap}
            if len(adj) != 1:
                raise ValueError('Non-manifold rim')
            wall = adj.pop()
            if wall in pairs:
                raise ValueError('Multiple rim segments on a single wall')
            pairs[wall] = eid
            explorer.Next()
        key = ('outer' if wire.IsSame(outer) else 'inner', frozenset(pairs))
        if not pairs or len(pairs) != mapped(wire, TopAbs_EDGE).Extent() or key in loops:
            raise ValueError('Incomplete or repeated cap wire')
        loops[key] = pairs
    if sum(k[0] == 'outer' for k in loops) != 1:
        raise ValueError('Expected a single exterior wire')
    return loops


def _check_wall(index, wall, top, bottom, axis, thickness):
    face = index.records[wall]
    a, b = index.edges[top], index.edges[bottom]
    kind = face['surface_type']
    if kind == 'Plane' and abs(dot(normal(index, wall), axis)) < 1e-8:
        expected = 'Line'
    elif kind == 'Cylinder' and abs(dot(face['geometry']['axis_direction'], axis)) > 1-1e-9:
        expected = 'Circle'
    else:
        raise ValueError('Non-axial or unsupported side surface')
    if (a['curve_type'] != expected or b['curve_type'] != expected
            or not close(a['length_mm'], b['length_mm'])
            or not close(face['area_mm2'], thickness * a['length_mm'])):
        raise ValueError('Wall area or edge types do not match the sweep')
    delta = [v * thickness for v in axis]
    upper = [sub(p, delta) for p in index.points(top)]
    lower = index.points(bottom)
    if not any(all(norm(sub(p, q)) <= 1e-5 for p, q in zip(upper, order))
               for order in (lower, lower[::-1])):
        raise ValueError('Opposing rim edges do not coincide after translation')
    rails = set(face['edge_ids']) - {top, bottom}
    # A periodic cylinder can have a single shared seam.
    if len(rails) != 2 and not (kind == 'Cylinder' and len(rails) == 1):
        raise ValueError('Additional trimming on wall')
    for eid in rails:
        edge = index.edges[eid]
        pts = index.points(eid)
        if (edge['curve_type'] != 'Line' or not close(edge['length_mm'], thickness)
                or not close(abs(dot(sub(pts[-1], pts[0]), axis)), thickness)):
            raise ValueError('Expected full thickness axial rails')


def discover(data, shape, excluded):
    """Called for a single valid solid. Abstain on any wall or ownership conflict."""
    index = GeometryIndex(data, shape)
    try:
        a, b, axis, thickness = _ends(index)
        edges = mapped(shape, TopAbs_EDGE)
        upper, lower = (_loops(index, edges, cap) for cap in (a, b))
        if upper.keys() != lower.keys():
            raise ValueError('Cap wires disagree on wall membership')
        ownership = Counter(w for loop in upper.values() for w in loop)
        if ownership != Counter(set(index.records) - {a, b}):
            raise ValueError('Walls must span both caps and belong to exactly one loop')
        outer = next(loop for (role, _), loop in upper.items() if role == 'outer')
        if (set(outer) | {a, b}) & excluded:
            raise ValueError('Existing verified feature owns a cap or an exterior wall')
        for key, loop in upper.items():
            for wall, edge in loop.items():
                _check_wall(index, wall, edge, lower[key][wall], axis, thickness)
    except ValueError as exc:
        return None, {'accepted': False, 'reason': str(exc)}

    geometry = {
        'thickness_mm': thickness, 'axis_direction': axis,
        'perimeter_mm': sum(index.edges[e]['length_mm'] for e in outer.values()),
        'ordered_wall_face_ids': list(outer), 'ordered_rim_edge_ids': list(outer.values()),
        'rim_face_id': a, 'inner_loop_count': len(upper)-1,
        'segment_counts': dict(Counter(index.edges[e]['curve_type'] for e in outer.values())),
        'dimensions_source': 'computed_from_geometry',
        'scope': 'Exterior boundary of a uniform plate; machining intent is unspecified.'}
    return {'face_ids': sorted(outer), 'context_face_ids': [a, b],
            'geometry': geometry}, {'accepted': True}
