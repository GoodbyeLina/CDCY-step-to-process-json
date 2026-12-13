"""Geometry-only constraints on frozen AAGNet predictions; no review-label input."""
from collections import Counter
import copy
import math

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_FACE,TopAbs_SOLID,TopAbs_IN,TopAbs_OUT
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt
from extract_step import mapped,xyz
from step_features import canonical_axis,close,components,cylindrical_feature,dot,norm,sub
from aagnet.common import unique_mapping
from step_features import signature

HOLE_CLASSES = {'through_hole','blind_hole'}


def same_cylinder(a,b):
    if a['surface_type']!='Cylinder' or b['surface_type']!='Cylinder':
        return False
    ga,gb = a['geometry'],b['geometry']
    pa,da = canonical_axis(ga['axis_point_mm'],ga['axis_direction'])
    pb,db = canonical_axis(gb['axis_point_mm'],gb['axis_direction'])
    return close(ga['radius_mm'],gb['radius_mm']) and norm(sub(pa,pb))<1e-5 and norm(sub(da,db))<1e-8


def cylindrical_side(face,record,shape):
    """Corroborate orientation by material/void probes on both radial sides."""
    surface = BRepAdaptor_Surface(face,True)
    u0,u1,v0,v1 = surface.FirstUParameter(),surface.LastUParameter(),surface.FirstVParameter(),surface.LastVParameter()
    result = {'classification':'unknown','sample_counts':{},'valid_trimmed_samples':0}
    if not all(math.isfinite(x) and abs(x)<1e50 for x in (u0,u1,v0,v1)):
        return result
    g = record['geometry']; radius = g['radius_mm']
    p,d = canonical_axis(g['axis_point_mm'],g['axis_direction'])
    epsilon = max(1e-5,100*record.get('kernel_tolerance_mm',1e-7),min(1e-3,radius*1e-4))
    if epsilon>radius*0.01:
        return result
    votes = Counter()
    for fu in (.1,.3,.5,.7,.9):
        for fv in (.1,.3,.5,.7,.9):
            q = surface.Value(u0+(u1-u0)*fu,v0+(v1-v0)*fv)
            if BRepClass_FaceClassifier(face,q,1e-7).State()!=TopAbs_IN:
                continue
            result['valid_trimmed_samples'] += 1
            point = xyz(q); t = dot(sub(point,p),d)
            radial = sub(point,[p[j]+t*d[j] for j in range(3)])
            length = norm(radial)
            if length<1e-8:
                continue
            delta = [epsilon*x/length for x in radial]
            plus = BRepClass3d_SolidClassifier(shape,gp_Pnt(*[point[j]+delta[j] for j in range(3)]),1e-7).State()
            minus = BRepClass3d_SolidClassifier(shape,gp_Pnt(*[point[j]-delta[j] for j in range(3)]),1e-7).State()
            if plus==TopAbs_IN and minus==TopAbs_OUT:
                votes['inner'] += 1
            elif plus==TopAbs_OUT and minus==TopAbs_IN:
                votes['outer'] += 1
            else:
                votes['ambiguous'] += 1
    result['sample_counts'] = dict(votes)
    result['probe_offset_mm'] = epsilon
    expected = 'inner' if record['orientation']=='TopAbs_REVERSED' else 'outer' if record['orientation']=='TopAbs_FORWARD' else None
    if expected and votes[expected]>=3 and not sum(v for k,v in votes.items() if k!=expected):
        result['classification'] = expected
    return result


def compound_context(ids,records):
    """Flag coaxial diameter changes across a shared plane, without naming a feature."""
    first = records[ids[0]]['geometry']
    p,d = canonical_axis(first['axis_point_mm'],first['axis_direction'])
    found = []
    for floor in {j for i in ids for j in records[i]['adjacent_face_ids'] if j not in ids}:
        f = records[floor]
        if f['surface_type']!='Plane' or abs(dot(f['geometry']['surface_normal'],d))<1-1e-8:
            continue
        for j in f['adjacent_face_ids']:
            other = records[j]
            if j in ids or other['surface_type']!='Cylinder' or other['orientation']!='TopAbs_REVERSED':
                continue
            g = other['geometry']; q,e = canonical_axis(g['axis_point_mm'],g['axis_direction'])
            if norm(sub(p,q))<1e-5 and norm(sub(d,e))<1e-8 and not close(g['radius_mm'],first['radius_mm']):
                found.append({'shared_plane_face_id':floor,'other_cylinder_face_id':j})
    return found


def constrain(geometry,shape,raw,compound_holes=False,edge_finishing=False,extended_features=False,
              outer_profiles=False):
    """Use only source geometry and raw network outputs; never production features."""
    extended_features = extended_features or outer_profiles
    compound_holes = compound_holes or extended_features
    edge_finishing = edge_finishing or extended_features
    face_map = mapped(shape,TopAbs_FACE)
    mapping = unique_mapping({f['aagnet_face_index']:f['signature'] for f in raw['faces']},
        {i:signature(TopoDS.Face_s(face_map.FindKey(i))) for i in range(1,face_map.Extent()+1)})
    records = {f['id']:f for f in geometry['faces']}
    neighbors = {i:set(f['adjacent_face_ids']) for i,f in records.items()}
    predicted = {mapping[f['aagnet_face_index']]:copy.deepcopy(f) for f in raw['faces']}
    for i,f in predicted.items():
        f['geometry_face_id'] = i
        f['model_predicted_class'] = f['predicted_class']
        f['decision_source'] = 'neural_prediction'
    proposals = []
    for p in raw['features']:
        proposals.append({'id':p['id'],'class':p['class'],
                          'ids':{mapping[i] for i in p['aagnet_face_indices']}})
    valid_solid = (geometry['shape_valid'] and mapped(shape,TopAbs_SOLID).Extent()==1 and
                   geometry['overall']['signed_volume_mm3']>0)
    sides = {}
    for i,f in records.items():
        if f['surface_type']=='Cylinder':
            sides[i] = cylindrical_side(TopoDS.Face_s(face_map.FindKey(i)),f,shape) if valid_solid else {'classification':'unknown','reason':'invalid_or_non_single_solid'}
    hole_seeds = {i for i,f in predicted.items() if f['predicted_class'] in HOLE_CLASSES}
    # Include proposal-level hole claims even if individual semantic votes differ.
    claimed = hole_seeds | {i for p in proposals if p['class'] in HOLE_CLASSES for i in p['ids']}
    inner = {i for i,s in sides.items() if s['classification']=='inner'}
    outer_claimed = {i for i in claimed if sides.get(i,{}).get('classification')=='outer'}
    features = []; consumed = set(); actions = []

    def add(ids,label,status,reasons,details=None):
        ids = sorted(ids)
        item = {'id':f'C{len(features)+1:04d}','class':label,'geometry_face_ids':ids,
                'aagnet_face_indices':sorted(predicted[i]['aagnet_face_index'] for i in ids),
                'bottom_face_indices':[], 'status':status,'issues':sorted(set(reasons)),
                'source_proposal_ids':[p['id'] for p in proposals if p['ids'] & set(ids)],
                'geometry':details or {},'review_required':status!='geometry_checks_passed'}
        features.append(item); consumed.update(ids)
        return item

    cylinder_groups=components(inner,neighbors,lambda a,b:same_cylinder(records[a],records[b]))
    extended_discovery=None
    if extended_features and valid_solid:
        from aagnet.bores import discover as discover_bores
        found,extended_discovery=discover_bores(geometry,shape,cylinder_groups)
        for candidate in found:
            kind=candidate['type']
            item=add(candidate['face_ids'],kind,'geometry_checks_passed',[],candidate['geometry'])
            item.update(structure_type=kind,broad_class=kind,
                        context_face_ids=candidate['context_face_ids'],component_roles=candidate['component_roles'],
                        design_tolerances=None,tolerance_status='not_assessed_by_this_experiment')
            for i in candidate['face_ids']:
                predicted[i].update(predicted_class=kind,structure_type=kind,
                    decision_source='geometry_verified_extended_bore',decision_score=None)
    discovery=None
    if compound_holes and valid_solid:
        from aagnet.compound import discover
        found,discovery=discover(geometry,shape,[g for g in cylinder_groups if not set(g)&consumed])
        for candidate in found:
            kind=candidate['type']; broad='blind_hole' if kind=='drill_point_blind_hole' else kind
            item=add(candidate['face_ids'],kind,'geometry_checks_passed',[],candidate['geometry'])
            item.update(structure_type=kind,broad_class=broad,
                        context_face_ids=candidate['context_face_ids'],component_roles=candidate['component_roles'],
                        design_tolerances=None,tolerance_status='not_assessed_by_this_experiment')
            for i in candidate['face_ids']:
                predicted[i]['predicted_class']=broad
                predicted[i]['structure_type']=kind
                predicted[i]['decision_source']='geometry_verified_compound_hole'
                predicted[i]['decision_score']=None
    prismatic_discovery=None
    if extended_features and valid_solid:
        from aagnet.prismatic import discover as discover_prismatic
        found,prismatic_discovery=discover_prismatic(geometry,shape,consumed)
        for candidate in found:
            kind=candidate['type']
            item=add(candidate['face_ids'],kind,'geometry_checks_passed',[],candidate['geometry'])
            item.update(structure_type=kind,broad_class=kind,
                        context_face_ids=candidate['context_face_ids'],component_roles=candidate['component_roles'],
                        design_tolerances=None,tolerance_status='not_assessed_by_this_experiment')
            for i in candidate['face_ids']:
                predicted[i].update(predicted_class=kind,structure_type=kind,
                    decision_source='geometry_verified_prismatic_cell',decision_score=None)
    finishing_discovery=None
    if edge_finishing and valid_solid:
        from aagnet.edge_finishing import discover as discover_finishing
        found,finishing_discovery=discover_finishing(geometry,shape,consumed)
        for candidate in found:
            kind=candidate['type'];broad='round' if kind.endswith('fillet') else 'chamfer'
            item=add(candidate['face_ids'],kind,'geometry_checks_passed',[],candidate['geometry'])
            item.update(structure_type=kind,broad_class=broad,
                        context_face_ids=candidate['context_face_ids'],component_roles=candidate['component_roles'],
                        material_evidence=candidate['material_evidence'],design_tolerances=None,
                        tolerance_status='not_assessed_by_this_experiment')
            for i in candidate['face_ids']:
                predicted[i]['predicted_class']=broad
                predicted[i]['structure_type']=kind
                predicted[i]['decision_source']='geometry_verified_edge_finishing'
                predicted[i]['decision_score']=None
    profile = None
    profile_check = {'accepted': False, 'reason': 'Requires a single valid solid'}
    if outer_profiles and valid_solid:
        from aagnet.outer_profile import discover as discover_profile
        profile, profile_check = discover_profile(geometry, shape, consumed)
        if profile:
            # Concave exterior arcs can pass the inner-material test for a
            # cylinder. Reserve only verified exterior walls, never inner rims.
            consumed.update(profile['face_ids'])
    for group in cylinder_groups:
        if set(group)&consumed:
            if not set(group).issubset(consumed):
                raise ValueError('Compound discovery only partly consumed a cylindrical wall group')
            continue
        # A verified plate's remaining inner walls may define a closed hole
        # even if the network assigned the entire part to stock.
        if not profile and not set(group)&claimed:
            continue
        measured = cylindrical_feature(group,geometry,shape,True)
        context = compound_context(group,records)
        checked = measured['status']=='validated_simple_geometry' and not context
        issues = list(measured['issues'])
        owned = list(group)
        if checked and measured['type']=='flat_bottom_blind_hole':
            radius = records[group[0]]['geometry']['radius_mm']
            for bottom in measured['support_face_ids']:
                f = records[bottom]
                if (not close(f['area_mm2'],math.pi*radius*radius) or
                        not set(f['adjacent_face_ids']).issubset(group)):
                    checked = False
                    issues.append('blind_bottom_not_an_exclusive_complete_disk')
            if checked:
                owned.extend(measured['support_face_ids'])
        if checked:
            label = 'through_hole' if measured['type']=='through_hole' else 'blind_hole'
        elif set(group)&claimed:
            votes = Counter(predicted[i]['model_predicted_class'] for i in group
                            if predicted[i]['model_predicted_class'] in HOLE_CLASSES)
            label = votes.most_common(1)[0][0] if votes else next(
                p['class'] for p in proposals if p['class'] in HOLE_CLASSES and p['ids'] & set(group))
        else:
            continue
        if context:
            issues.append('coaxial_diameter_step_requires_compound_feature_review')
        add(owned,label,'geometry_checks_passed' if checked else 'needs_review',issues,
            {**measured['geometry'],'compound_context':context,
             'validation':'same axis, same radius, connected wall, inner side probes; circular boundary/end checks'})
        for i in owned:
            predicted[i]['predicted_class'] = label
            predicted[i]['decision_source'] = 'geometry_checked_hole' if checked else 'geometry_grouped_neural_hypothesis'
            predicted[i]['decision_score'] = None
    if profile:
        kind = 'outer_profile'
        item = add(profile['face_ids'], kind, 'geometry_checks_passed', [], profile['geometry'])
        item.update(structure_type=kind, broad_class=kind,
                    context_face_ids=profile['context_face_ids'],
                    component_roles={'walls': profile['face_ids']},
                    design_tolerances=None, tolerance_status='not_assessed_by_this_experiment')
        for i in profile['face_ids']:
            predicted[i].update(predicted_class=kind, structure_type=kind,
                                decision_source='geometry_verified_outer_profile', decision_score=None)
    for group in components(outer_claimed-consumed,neighbors,lambda a,b:same_cylinder(records[a],records[b])):
        add(group,'external_cylinder','hole_label_rejected',['outer_material_side_disagrees_with_hole'],
            {'semantic_limit':'External cylinder only; flange/shaft/fillet manufacturing meaning remains unconfirmed.'})
        for i in group:
            predicted[i]['predicted_class'] = 'external_cylinder'
            predicted[i]['decision_source'] = 'material_side_probes_and_orientation'
            predicted[i]['decision_score'] = None
            actions.append({'action':'reject_outer_surface_as_hole','geometry_face_id':i,
                            'model_class':predicted[i]['model_predicted_class']})
    unresolved = claimed-consumed
    for i in sorted(unresolved):
        # Keep unsupported hole claims visible; do not silently invent a hole.
        if predicted[i]['predicted_class'] in HOLE_CLASSES or any(p['class'] in HOLE_CLASSES and i in p['ids'] for p in proposals):
            predicted[i]['predicted_class'] = 'unresolved_hole_candidate'
            predicted[i]['decision_source'] = 'insufficient_geometric_hole_evidence'
            predicted[i]['decision_score'] = None
            add([i],'unresolved_hole_candidate','needs_review',['no_verified_inner_cylindrical_wall'])
    for p in proposals:
        remainder = p['ids']-consumed
        for group in components(remainder,neighbors):
            add(group,p['class'],'needs_review',['non_hole_feature_not_validated_by_these_constraints'])
    for p in proposals:
        affected = [f for f in features if set(f['geometry_face_ids']) & p['ids']]
        if len(affected)>1:
            actions.append({'action':'split_proposal_by_geometry','source_proposal_id':p['id'],
                            'result_ids':[f['id'] for f in affected]})
    membership = Counter(i for f in features for i in f['geometry_face_ids'])
    if any(n!=1 for n in membership.values()):
        raise ValueError('Constrained feature ownership overlaps')
    for i,f in predicted.items():
        if i in sides:
            f['material_side_evidence'] = sides[i]
    return {'schema':'cdcy.aagnet-constrained.v1','source_filename':raw['source_filename'],
            'source_sha256':raw['source_sha256'],'engine':copy.deepcopy(raw['engine']),
            'constraints':{'version':5 if outer_profiles else 4 if extended_features else 3 if edge_finishing else 2 if compound_holes else 1,'review_labels_used':False,
                **({'outer_profile_discovery':profile_check} if outer_profiles else {}),
                'extended_features_enabled':extended_features,'extended_bore_discovery':extended_discovery,
                'prismatic_discovery':prismatic_discovery,
                'compound_holes_enabled':compound_holes,'compound_discovery':discovery,
                'edge_finishing_enabled':edge_finishing,'edge_finishing_discovery':finishing_discovery,
                'rules':['coaxial_equal_radius_connected_cylinder_walls','trimmed_face_radial_material_probes',
                         'orientation_agreement','circular_boundary_and_end_conditions']+
                        (['compound_shoulder_and_conical_bottom_discovery','nominal_compound_void_volume_check',
                          'overlapping_hypotheses_abstention'] if compound_holes else ['compound_step_abstention'])+
                        (['two_support_g1_cylindrical_fillets','bounded_two_plane_bevel_with_support_scale_gate',
                          'coaxial_conical_bevel_with_planar_rim','oriented_surface_material_probes'] if edge_finishing else [])+
                        (['whole_stepped_bore_end_conditions','full_frustum_countersunk_mouth',
                          'crossing_bore_wall_boolean_coverage','exact_floor_prism_void_and_rim_checks'] if extended_features else [])+
                        (['paired_plate_rims_and_full_axial_walls'] if outer_profiles else []),
                'semantic_limit':'Geometric structure checks only; no inferred machining history, design tolerances or automatic human confirmation.'},
            'faces':[predicted[i] for i in sorted(predicted)],'features':features,
            'graph_edges':copy.deepcopy(raw['graph_edges']),'actions':actions,
            'status':'experimental_geometry_constrained_prediction','preview_mesh':copy.deepcopy(raw.get('preview_mesh',[]))}
