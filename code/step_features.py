"""Conservative geometric grouping and explicit PMI association; no AI calls."""
import hashlib
import json
import math
from pathlib import Path

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX, TopAbs_SOLID, TopAbs_IN, TopAbs_OUT
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.gp import gp_Pnt
from extract_step import bounds, mapped, xyz


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def norm(v):
    return math.sqrt(dot(v, v))


def sub(a, b):
    return [x-y for x, y in zip(a, b)]


def canonical_axis(point, direction):
    d = list(direction)
    for component in d:
        if abs(component) > 1e-10:
            if component < 0:
                d = [-v for v in d]
            break
    return [point[i]-dot(point, d)*d[i] for i in range(3)], d


def close(a, b, tol=1e-5):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=tol)


def signature(face):
    surf = BRepAdaptor_Surface(face)
    kind = surf.GetType().name.replace('GeomAbs_', '')
    if kind not in ('Plane', 'Cylinder', 'Cone', 'Sphere', 'Torus'):
        return kind, None
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    box = bounds(face)
    values = [props.Mass(), *xyz(props.CentreOfMass()), *box['min'], *box['max']]
    for kind_enum in (TopAbs_EDGE, TopAbs_VERTEX):
        children = mapped(face, kind_enum)
        measures = []
        for i in range(1, children.Extent()+1):
            child = children.FindKey(i)
            if kind_enum == TopAbs_EDGE:
                prop = GProp_GProps()
                BRepGProp.LinearProperties_s(child, prop)
                measures.append([prop.Mass(), *xyz(prop.CentreOfMass())])
            else:
                measures.append(xyz(BRep_Tool.Pnt_s(TopoDS.Vertex_s(child))))
        values.append(children.Extent())
        for measure in sorted(measures, key=lambda row: tuple(round(v, 6) for v in row)):
            values.extend(measure)
    if kind == 'Cylinder':
        cyl = surf.Cylinder()
        p, d = canonical_axis(xyz(cyl.Location()), xyz(cyl.Axis().Direction()))
        values.extend([cyl.Radius(), *p, *d])
    return kind + ':' + face.Orientation().name, values


def face_fingerprint(face):
    kind, values = signature(face)
    if values is None:
        raise ValueError('Review fingerprints currently require analytic faces')
    payload = [kind, [round(value, 7) for value in values]]
    return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()


def apply_reviews(data, shape, review_path):
    """Apply explicit human confirmations only to the bound, unchanged source face."""
    path = Path(review_path)
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    if raw.get('schema') != 'cdcy.feature-review.v1':
        raise ValueError('Unsupported review schema')
    if raw.get('source_sha256', '').lower() != data['source']['sha256'].lower():
        raise ValueError('Review is stale or belongs to another STEP')
    manufacturing = data.get('manufacturing')
    if manufacturing is None:
        raise ValueError('Human feature review requires Analysis Situs feature association')
    mapping = manufacturing['face_mapping']['analysis_situs_to_geometry']
    faces = mapped(shape, TopAbs_FACE)
    seen = set()
    pending = []
    for record in raw['confirmations']:
        if record.get('decision') != 'confirmed' or record.get('type') != 'internal_fillet' or record.get('confirmed_by') != 'user':
            raise ValueError('Unsupported or unattributed review decision')
        asi_id = record['analysis_situs_face_id']
        fid = mapping.get(asi_id)
        if fid is None or fid in seen:
            raise ValueError('Review face is unmapped or confirmed more than once')
        seen.add(fid)
        face = TopoDS.Face_s(faces.FindKey(fid))
        if face_fingerprint(face) != record['face_fingerprint']:
            raise ValueError('Reviewed face geometry changed; confirmation must be renewed')
        geom = data['faces'][fid-1]['geometry']
        radius = record['radius_mm']
        if (isinstance(radius, bool) or not isinstance(radius, (float, int)) or
                not math.isfinite(radius) or radius <= 0 or not close(radius, geom.get('radius_mm', -1))):
            raise ValueError('Confirmed radius disagrees with measured geometry')
        if data['faces'][fid-1]['surface_type'] != 'Cylinder' or face.Orientation().name != 'TopAbs_REVERSED':
            raise ValueError('An internal cylindrical fillet requires an inward cylindrical face')
        matches = [f for f in manufacturing['features'] if f['face_ids'] == [fid] and
                   f['type'] == 'blend_candidate_group' and f['status'] == 'needs_review']
        if len(matches) != 1:
            raise ValueError('Review no longer corresponds to one unresolved blend candidate')
        pending.append((matches[0], record, geom))
    for feature, record, geom in pending:
        feature['type'] = 'internal_fillet'
        feature['status'] = 'human_confirmed'
        feature['automatic_issues_before_review'] = feature['issues']
        feature['issues'] = []
        feature['geometry'].update(radius_mm=geom['radius_mm'], axial_span_mm=geom['axial_span_mm'],
                                   axis_point_mm=geom['axis_point_mm'], axis_direction=geom['axis_direction'],
                                   axial_endpoints_mm=geom['axial_endpoints_mm'])
        feature['human_confirmation'] = record
    manufacturing['summary']['human_confirmed'] = len(pending)
    manufacturing['summary']['needs_review'] = sum(f['status'] == 'needs_review' for f in manufacturing['features'])
    manufacturing['review_application'] = {'review_file': path.name,
                                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def match_faces(source_faces, target_faces):
    """Only accept reciprocal unique signatures; ambiguity is never resolved by index."""
    source = {i: signature(TopoDS.Face_s(source_faces.FindKey(i))) for i in range(1, source_faces.Extent()+1)}
    target = {i: signature(TopoDS.Face_s(target_faces.FindKey(i))) for i in range(1, target_faces.Extent()+1)}
    options = {}
    for i, (kind, values) in source.items():
        options[i] = []
        if values is None:
            continue
        for j, (other_kind, other_values) in target.items():
            if kind == other_kind and other_values is not None and len(values) == len(other_values):
                if all(close(a, b) for a, b in zip(values, other_values)):
                    options[i].append(j)
    result = {}
    for i, choices in options.items():
        if len(choices) == 1 and sum(choices[0] in candidates for candidates in options.values()) == 1:
            result[i] = choices[0]
    return result, {i: choices for i, choices in options.items() if i not in result}


def adjacency(shape):
    faces, edges = mapped(shape, TopAbs_FACE), mapped(shape, TopAbs_EDGE)
    incident = {i: set() for i in range(1, edges.Extent()+1)}
    for i in range(1, faces.Extent()+1):
        local = mapped(faces.FindKey(i), TopAbs_EDGE)
        for j in range(1, local.Extent()+1):
            incident[edges.FindIndex(local.FindKey(j))].add(i)
    return {tuple(sorted((a, b))) for fs in incident.values() for a in fs for b in fs if a != b}


def load_candidates(data, shape, result_path):
    path = Path(result_path)
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    if raw['source_sha256'].lower() != data['source']['sha256'].lower():
        raise ValueError('Candidate JSON belongs to a different source STEP')
    if not raw['shape_valid']:
        raise ValueError('Analysis Situs marked the input geometry invalid')
    exports = raw.get('geometry_export')
    if not exports:
        raise ValueError('Re-run Analysis Situs probe with -ExportGeometry; face indices alone are insufficient')
    for filename, key in (('model.brep', 'brep_sha256'), ('aag.json', 'aag_sha256')):
        if hashlib.sha256((path.parent/filename).read_bytes()).hexdigest() != exports[key].lower():
            raise ValueError(f'Export integrity check failed: {filename}')
    exported = TopoDS_Shape()
    if not BRepTools.Read_s(exported, str(path.parent/'model.brep'), BRep_Builder()):
        raise ValueError('Cannot read exported BREP')
    exported_faces = mapped(exported, TopAbs_FACE)
    graph = json.loads((path.parent/'aag.json').read_text())
    if set(map(int, graph['nodes'])) != set(range(1, exported_faces.Extent()+1)):
        raise ValueError('AAG face count differs from exported BREP')
    if adjacency(exported) != {tuple(sorted((int(arc[0]), int(arc[1])))) for arc in graph['arcs']}:
        raise ValueError('AAG face indices differ from exported BREP adjacency')
    for i in range(1, exported_faces.Extent()+1):
        kind = BRepAdaptor_Surface(TopoDS.Face_s(exported_faces.FindKey(i))).GetType().name.replace('GeomAbs_', '').lower()
        if kind in ('plane', 'cylinder', 'cone', 'sphere', 'torus') and graph['nodes'][str(i)]['surface'].lower() != kind:
            raise ValueError('AAG and exported BREP surface types differ')
    face_mapping, unresolved = match_faces(exported_faces, mapped(shape, TopAbs_FACE))
    sets = {}
    unmapped_candidates = {}
    for cmd, result in raw['recognition'].items():
        ids = result['face_ids']
        if any(i not in range(1, exported_faces.Extent()+1) for i in ids):
            raise ValueError('Invalid candidate face index')
        sets[cmd] = {face_mapping[i] for i in ids if i in face_mapping}
        unmapped_candidates[cmd] = [i for i in ids if i not in face_mapping]
    return sets, {'method': 'BREP/AAG topology check and reciprocal unique analytic face signatures',
                  'analysis_situs_to_geometry': face_mapping,
                  'unresolved_analysis_situs_faces': unresolved,
                  'unmapped_candidates': unmapped_candidates,
                  'matching_linear_tolerance_mm': 1e-5}


def components(ids, neighbors, compatible=lambda a, b: True):
    remaining = set(ids)
    groups = []
    while remaining:
        seed = min(remaining)
        stack, group = [seed], set()
        while stack:
            i = stack.pop()
            if i not in remaining:
                continue
            remaining.remove(i)
            group.add(i)
            stack.extend(j for j in neighbors[i] if j in remaining and compatible(i, j))
        groups.append(sorted(group))
    return groups


def cylindrical_feature(ids, data, shape, is_hole):
    faces = mapped(shape, TopAbs_FACE)
    records = {f['id']: f for f in data['faces']}
    edges = {e['id']: e for e in data['edges']}
    edge_shapes = mapped(shape, TopAbs_EDGE)
    first = records[ids[0]]['geometry']
    p, d = canonical_axis(first['axis_point_mm'], first['axis_direction'])
    radius = first['radius_mm']
    ts = [dot(point, d) for i in ids for point in records[i]['geometry']['axial_endpoints_mm']]
    lo, hi = min(ts), max(ts)
    ends = [[p[j]+t*d[j] for j in range(3)] for t in (lo, hi)]
    issues, supports = [], set()
    if mapped(shape, TopAbs_SOLID).Extent() != 1:
        issues.append('not_a_single_solid')
    for i in ids:
        face = TopoDS.Face_s(faces.FindKey(i))
        # Analytic cylinder D1 normal agrees with radial direction before face orientation.
        inward = face.Orientation().name == 'TopAbs_REVERSED'
        if inward != is_hole:
            issues.append('candidate_normal_disagrees_with_hole_or_shaft')
    expected_area = 2*math.pi*radius*(hi-lo)
    if not close(sum(records[i]['area_mm2'] for i in ids), expected_area, max(1e-5, expected_area*1e-7)):
        issues.append('incomplete_or_intersected_cylinder_wall')
    end_edges = [[], []]
    for eid in sorted({e for i in ids for e in records[i]['edge_ids']}):
        edge = edges[eid]
        local_faces = set(edge['face_ids']) & set(ids)
        if len(local_faces) == 2:
            continue
        if any(BRep_Tool.IsClosed_s(TopoDS.Edge_s(edge_shapes.FindKey(eid)), TopoDS.Face_s(faces.FindKey(i))) for i in local_faces):
            continue
        if edge['degenerated']:
            continue
        if edge.get('curve_type') != 'Circle' or not close(edge.get('radius_mm', 0), radius):
            issues.append('non_circular_wall_boundary')
            continue
        end = min(range(2), key=lambda k: norm(sub(edge['center_mm'], ends[k])))
        if norm(sub(edge['center_mm'], ends[end])) > 1e-5:
            issues.append('wall_boundary_not_at_axial_end')
        end_edges[end].append(edge)
    end_states = []
    for k in range(2):
        if not close(sum(e['length_mm'] for e in end_edges[k]), 2*math.pi*radius, 1e-5):
            issues.append('end_ring_not_complete')
        outside_faces = {j for edge in end_edges[k] for j in edge['face_ids'] if j not in ids}
        if not outside_faces:
            end_states.append('unknown')
            continue
        states = set()
        for i in outside_faces:
            rec = records[i]
            if rec['surface_type'] != 'Plane' or abs(dot(rec['geometry']['surface_normal'], d)) < 1-1e-8:
                states.add('unknown')
                continue
            classification = BRepClass_FaceClassifier(TopoDS.Face_s(faces.FindKey(i)), gp_Pnt(*ends[k]), 1e-6).State()
            if classification == TopAbs_IN:
                states.add('closed')
                supports.add(i)
            elif classification == TopAbs_OUT:
                states.add('open')
            else:
                states.add('unknown')
        end_states.append(next(iter(states)) if len(states) == 1 else 'unknown')
    if 'unknown' in end_states:
        issues.append('end_condition_unresolved')
    if not is_hole:
        feature_type = 'cylindrical_shaft_segment'
    elif end_states == ['open', 'open']:
        feature_type = 'through_hole'
    elif sorted(end_states) == ['closed', 'open']:
        feature_type = 'flat_bottom_blind_hole'
    else:
        feature_type = 'cylindrical_hole_candidate'
        issues.append('not_a_simple_open_or_flat_bottom_hole')
    issues = sorted(set(issues))
    return {'type': feature_type if not issues else ('cylindrical_hole_candidate' if is_hole else 'shaft_candidate'),
            'status': 'validated_simple_geometry' if not issues else 'needs_review',
            'face_ids': ids, 'support_face_ids': sorted(supports),
            'geometry': {'diameter_mm': radius*2, 'axis_point_mm': p, 'axis_direction': d,
                         'axial_endpoints_mm': ends, 'axial_span_mm': hi-lo,
                         'depth_mm': hi-lo if is_hole and not issues else None,
                         'end_conditions': end_states},
            'issues': issues}


def obround_slot(ids, data, shape):
    """Recognize only two parallel semicircular ends and two straight tangent walls."""
    records = {f['id']: f for f in data['faces']}
    cylinders = [i for i in ids if records[i]['surface_type'] == 'Cylinder']
    planes = [i for i in ids if records[i]['surface_type'] == 'Plane']
    if len(planes) != 2 or len(cylinders) < 2 or len(planes)+len(cylinders) != len(ids):
        return None
    faces = mapped(shape, TopAbs_FACE)
    edge_shapes = mapped(shape, TopAbs_EDGE)
    edges = {e['id']: e for e in data['edges']}
    first = records[cylinders[0]]['geometry']
    radius = first['radius_mm']
    p, d = canonical_axis(first['axis_point_mm'], first['axis_direction'])
    centers = [p]
    ts = []
    for i in cylinders:
        g = records[i]['geometry']
        q, direction = canonical_axis(g['axis_point_mm'], g['axis_direction'])
        if not close(g['radius_mm'], radius) or norm(sub(d, direction)) > 1e-8:
            return None
        if faces.FindKey(i).Orientation().name != 'TopAbs_REVERSED':
            return None
        if not any(norm(sub(q, c)) < 1e-5 for c in centers):
            centers.append(q)
        ts.extend(dot(point, d) for point in g['axial_endpoints_mm'])
    if len(centers) != 2:
        return None
    lo, hi = min(ts), max(ts)
    span = hi-lo
    separation = norm(sub(centers[1], centers[0]))
    if span <= 1e-5 or separation <= 1e-5:
        return None
    center = [(a+b)/2 for a, b in zip(*centers)]
    long_dir = [v/separation for v in sub(centers[1], centers[0])]
    for i in planes:
        f = records[i]
        normal = f['geometry']['surface_normal']
        if abs(dot(normal, d)) > 1e-8 or abs(dot(normal, long_dir)) > 1e-8:
            return None
        if not all(close(abs(dot(sub(c, f['geometry']['point_mm']), normal)), radius) for c in centers):
            return None
        if not close(f['area_mm2'], separation*span, 1e-5):
            return None
        sign = -1 if faces.FindKey(i).Orientation().name == 'TopAbs_REVERSED' else 1
        if dot([v*sign for v in normal], sub(center, f['centroid_mm'])) <= 0:
            return None
    # Every curved end must cover one semicircle over the same axial interval.
    for c in centers:
        local = [i for i in cylinders if norm(sub(canonical_axis(records[i]['geometry']['axis_point_mm'], records[i]['geometry']['axis_direction'])[0], c)) < 1e-5]
        if not close(sum(records[i]['area_mm2'] for i in local), math.pi*radius*span, 1e-5):
            return None
    ends = [[center[j]+t*d[j] for j in range(3)] for t in (lo, hi)]
    perimeter = 2*math.pi*radius + 2*separation
    end_edges = [[], []]
    for eid in sorted({e for i in ids for e in records[i]['edge_ids']}):
        edge = edges[eid]
        local_faces = set(edge['face_ids']) & set(ids)
        if len(local_faces) == 2 or edge['degenerated']:
            continue
        if any(BRep_Tool.IsClosed_s(TopoDS.Edge_s(edge_shapes.FindKey(eid)), TopoDS.Face_s(faces.FindKey(i))) for i in local_faces):
            continue
        prop = GProp_GProps()
        BRepGProp.LinearProperties_s(edge_shapes.FindKey(eid), prop)
        t = dot(xyz(prop.CentreOfMass()), d)
        end = min(range(2), key=lambda k: abs(t-(lo,hi)[k]))
        if not close(t, (lo,hi)[end]):
            return None
        if edge.get('curve_type') == 'Circle':
            if not close(edge['radius_mm'], radius) or abs(abs(dot(edge['axis_direction'], d))-1) > 1e-8:
                return None
        elif edge.get('curve_type') != 'Line':
            return None
        end_edges[end].append(edge)
    states, supports = [], set()
    for k in range(2):
        if not close(sum(e['length_mm'] for e in end_edges[k]), perimeter, 1e-5):
            return None
        adjacent = {i for e in end_edges[k] for i in e['face_ids'] if i not in ids}
        for i in adjacent:
            rec = records[i]
            if rec['surface_type'] != 'Plane' or abs(dot(rec['geometry']['surface_normal'], d)) < 1-1e-8:
                return None
        if not adjacent:
            return None
        # Boolean operations may split a planar floor into several faces.
        # Classify material just beyond the axial end instead of expecting
        # the center to lie inside every individual floor patch.
        epsilon = min(1e-4, span*1e-4, radius*1e-4)
        probe = [ends[k][j] + (-1 if k == 0 else 1)*epsilon*d[j] for j in range(3)]
        state = BRepClass3d_SolidClassifier(shape, gp_Pnt(*probe), 1e-7).State()
        if state == TopAbs_IN:
            states.append('closed'); supports.update(adjacent)
        elif state == TopAbs_OUT:
            states.append('open')
        else:
            return None
    if states != ['open','open'] and sorted(states) != ['closed','open']:
        return None
    return {'type': 'through_obround_slot' if states == ['open','open'] else 'flat_bottom_obround_pocket',
            'status': 'validated_simple_geometry', 'face_ids': ids, 'support_face_ids': sorted(supports),
            'issues': [], 'geometry': {'width_mm': 2*radius, 'overall_length_mm': separation+2*radius,
                                      'end_radius_mm': radius, 'straight_length_mm': separation,
                                      'axis_direction': d, 'length_direction': long_dir,
                                      'axial_endpoints_mm': ends, 'depth_mm': span, 'end_conditions': states}}


def group_features(data, shape, candidates):
    records = {f['id']: f for f in data['faces']}
    neighbors = {i: set(f['adjacent_face_ids']) for i, f in records.items()}
    features, assigned = [], set()

    def same_cylinder(a, b):
        ga, gb = records[a]['geometry'], records[b]['geometry']
        pa, da = canonical_axis(ga['axis_point_mm'], ga['axis_direction'])
        pb, db = canonical_axis(gb['axis_point_mm'], gb['axis_direction'])
        return close(ga['radius_mm'], gb['radius_mm']) and norm(sub(pa, pb)) < 1e-5 and norm(sub(da, db)) < 1e-8

    for command, is_hole in (('recognize-holes', True), ('recognize-shafts', False)):
        ids = {i for i in candidates.get(command, set()) if records[i]['surface_type'] == 'Cylinder'}
        for group in components(ids, neighbors, same_cylinder):
            feature = cylindrical_feature(group, data, shape, is_hole)
            feature['source_command'] = command
            features.append(feature)
            assigned.update(group)
    # A connected cavity/blend candidate is not automatically a pocket or fillet.
    for command, kind in (('recognize-cavities', 'cavity_candidate_group'), ('recognize-blends', 'blend_candidate_group')):
        for group in components(candidates.get(command, set())-assigned, neighbors):
            slot = obround_slot(group, data, shape) if command == 'recognize-cavities' and mapped(shape, TopAbs_SOLID).Extent() == 1 else None
            if slot is not None:
                slot['source_command'] = command
                features.append(slot)
                assigned.update(group)
                continue
            boxes = [records[i]['bbox_mm'] for i in group]
            low = [min(box['min'][j] for box in boxes) for j in range(3)]
            high = [max(box['max'][j] for box in boxes) for j in range(3)]
            features.append({'type': kind, 'status': 'needs_review', 'face_ids': group,
                             'support_face_ids': [], 'source_command': command,
                             'geometry': {'bbox_mm': {'min': low, 'max': high, 'size': sub(high, low)}},
                             'issues': ['connected_candidates_do_not_define_a_verified_machining_feature']})
    for i, feature in enumerate(features, 1):
        feature['id'] = f'F{i:04d}'
        feature['pmi_refs'] = []
        feature['design_tolerances'] = None
    for kind in ('dimensions', 'geometric_tolerances', 'datums'):
        for item in data['pmi'][kind]:
            item['feature_links'] = []
            for target in item['targets']:
                target_ids = set(target['face_ids'])
                for feature in features:
                    overlap = target_ids & set(feature['face_ids'] + feature['support_face_ids'])
                    if overlap:
                        item['feature_links'].append({'feature_id': feature['id'], 'role': target['role'],
                                                      'matched_face_ids': sorted(overlap),
                                                      'relation': 'source_PMI_target_overlap_not_inferred_applicability'})
                        feature['pmi_refs'].append({'kind': kind, 'label': item['label'], 'role': target['role']})
                        if kind == 'geometric_tolerances' or (kind == 'dimensions' and
                                (item['plus_minus'] is not None or item['limits'] is not None or item['has_class_of_tolerance'])):
                            if feature['design_tolerances'] is None:
                                feature['design_tolerances'] = []
                            feature['design_tolerances'].append({'kind': kind, 'label': item['label']})
    return features


def associate(data, shape, result_path):
    if not data['shape_valid']:
        raise ValueError('Feature association requires valid geometry')
    sets, mapping = load_candidates(data, shape, result_path)
    features = group_features(data, shape, sets)
    covered = {i for f in features for i in f['face_ids']}
    ungrouped = {cmd: sorted(ids-covered) for cmd, ids in sets.items()}
    return {'status': 'partial_feature_coverage', 'face_mapping': mapping, 'features': features,
            'candidate_faces_not_grouped': ungrouped,
            'unlinked_pmi_labels': [item['label'] for kind in ('dimensions','geometric_tolerances','datums')
                                   for item in data['pmi'][kind] if not item['feature_links']],
            'limitations': ['Verified classes are complete cylinders and two-ended obround slots/pockets with planar ends.',
                            'Counterbores, conical bottoms, intersecting holes and general slots/pockets may remain candidates.',
                            'PMI links preserve source target overlap; multi-target dimensions are not assigned as individual size tolerances.'],
            'summary': {'feature_records': len(features),
                        'validated_simple_features': sum(f['status'] == 'validated_simple_geometry' for f in features),
                        'needs_review': sum(f['status'] == 'needs_review' for f in features)}}
