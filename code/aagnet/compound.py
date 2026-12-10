"""Discover compound holes from geometry, then apply strict existing validators."""
from collections import Counter
from itertools import combinations
import math

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder,BRepPrimAPI_MakeCone
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_SOLID
from OCP.gp import gp_Ax2,gp_Pnt,gp_Dir
from extract_step import mapped
from step_features import (canonical_axis,close,components,dot,norm,sub,
                           reviewed_hole,reviewed_open_counterbore)

COMPOUND_TYPES = {'counterbore','open_counterbore','drill_point_blind_hole'}


def describe_group(ids,records):
    first=records[ids[0]]['geometry']
    p,d=canonical_axis(first['axis_point_mm'],first['axis_direction'])
    ts=[dot(point,d) for i in ids for point in records[i]['geometry']['axial_endpoints_mm']]
    length=max(ts)-min(ts); radius=first['radius_mm']
    area=sum(records[i]['area_mm2'] for i in ids)
    return {'ids':ids,'axis_point':p,'axis_direction':d,'radius':radius,
            'complete':length>1e-5 and close(area,2*math.pi*radius*length,max(1e-5,2*math.pi*radius*length*1e-7))}


def coaxial(a,b):
    return norm(sub(a['axis_point'],b['axis_point']))<1e-5 and norm(sub(a['axis_direction'],b['axis_direction']))<1e-8


def assert_void(shape,tool,nominal_volume):
    common=BRepAlgoAPI_Common(shape,tool)
    if not common.IsDone():
        raise ValueError('Could not verify nominal compound-hole void')
    solids=mapped(common.Shape(),TopAbs_SOLID); material=0.0
    for i in range(1,solids.Extent()+1):
        props=GProp_GProps(); BRepGProp.VolumeProperties_s(solids.FindKey(i),props)
        material+=abs(props.Mass())
    if material>max(1e-7,nominal_volume*1e-8):
        raise ValueError('Material obstructs the nominal compound-hole volume')


def check_clearance(shape,kind,g):
    """Check full nominal volumes, rather than just an unobstructed axis."""
    def cylinder(a,b,radius):
        delta=sub(b,a); height=norm(delta)
        if height<1e-5:
            raise ValueError('Compound cylinder has no axial length')
        tool=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*a),gp_Dir(*delta)),radius,height).Shape()
        assert_void(shape,tool,math.pi*radius*radius*height)
    if kind in ('counterbore','open_counterbore'):
        cylinder(g['shoulder_center_mm'],g['pilot_exit_center_mm'],g['pilot_diameter_mm']/2)
        cylinder(g['shoulder_center_mm'],g['counterbore_entry_center_mm'],g['counterbore_diameter_mm']/2)
    else:
        radius=g['diameter_mm']/2
        cylinder(g['entry_center_mm'],g['cylinder_bottom_center_mm'],radius)
        delta=sub(g['cylinder_bottom_center_mm'],g['tip_mm']); height=norm(delta)
        tool=BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*g['tip_mm']),gp_Dir(*delta)),0,radius,height).Shape()
        assert_void(shape,tool,math.pi*radius*radius*height/3)


def discover(geometry,shape,cylinder_groups):
    """No filenames, review records, known radii or expected labels enter search."""
    records={f['id']:f for f in geometry['faces']}
    groups=[describe_group(ids,records) for ids in cylinder_groups]
    owner={i:k for k,g in enumerate(groups) for i in g['ids']}
    candidates=[]; rejected=Counter(); stepped_groups=set()
    for plane in records.values():
        if plane['surface_type']!='Plane':
            continue
        adjacent=sorted({owner[i] for i in plane['adjacent_face_ids'] if i in owner})
        for a,b in combinations(adjacent,2):
            small,large=sorted((groups[a],groups[b]),key=lambda g:g['radius'])
            if (not coaxial(small,large) or close(small['radius'],large['radius']) or
                    abs(dot(plane['geometry']['surface_normal'],small['axis_direction']))<1-1e-8):
                continue
            stepped_groups.update((a,b))
            if not small['complete']:
                rejected['incomplete_pilot_wall']+=1; continue
            kind='counterbore' if large['complete'] else 'open_counterbore'
            walls=sorted(small['ids']+large['ids'])
            try:
                if kind=='counterbore':
                    ids=sorted(walls+[plane['id']]); context=[]
                    g,roles=reviewed_hole(geometry,shape,ids,kind)
                else:
                    ids=walls; context=[plane['id']]
                    g,roles=reviewed_open_counterbore(geometry,shape,ids,context)
                check_clearance(shape,kind,g)
            except (ValueError,RuntimeError):
                rejected['stepped_bore_geometry_check_failed']+=1; continue
            candidates.append({'type':kind,'face_ids':ids,'context_face_ids':context,
                'geometry':{**g,'dimensions_source':'computed_from_geometry',
                            'void_check':'nominal pilot and large-bore cylinders contain no solid material',
                            'semantic_scope':'Geometric stepped bore; fastener purpose and manufacturing history not inferred.'},
                'component_roles':roles})
    cones={i for i,f in records.items() if f['surface_type']=='Cone'}
    cone_groups=components(cones,{i:set(records[i]['adjacent_face_ids']) for i in cones})
    for k,group in enumerate(groups):
        if not group['complete']:
            continue
        nearby={j for i in group['ids'] for j in records[i]['adjacent_face_ids']}
        for cone_ids in cone_groups:
            if not nearby & set(cone_ids):
                continue
            if k in stepped_groups:
                rejected['drill_bottom_with_diameter_steps_not_supported']+=1; continue
            ids=sorted(group['ids']+cone_ids)
            try:
                g,roles=reviewed_hole(geometry,shape,ids,'drill_point_blind_hole')
                check_clearance(shape,'drill_point_blind_hole',g)
            except (ValueError,RuntimeError):
                rejected['conical_bottom_geometry_check_failed']+=1; continue
            candidates.append({'type':'drill_point_blind_hole','face_ids':ids,'context_face_ids':[],
                'geometry':{**g,'dimensions_source':'computed_from_geometry',
                            'void_check':'nominal cylinder and complete conical tip contain no solid material',
                            'semantic_scope':'Geometric conical bottom; actual drilling history and tooling not inferred.'},
                'component_roles':roles})
    # A multistep bore may produce several valid sub-patterns. Do not greedily
    # select one and report it as the whole feature. Keep all overlaps reviewable.
    unique={ (c['type'],tuple(c['face_ids']),tuple(c['context_face_ids'])):c for c in candidates }
    candidates=sorted(unique.values(),key=lambda c:(min(c['face_ids']),c['type']))
    counts=Counter(i for c in candidates for i in c['face_ids'])
    ambiguous={i for i,count in counts.items() if count>1}
    accepted=[c for c in candidates if not set(c['face_ids']) & ambiguous]
    rejected['overlapping_compound_hypotheses']=len(candidates)-len(accepted)
    return accepted,{'accepted_counts':dict(Counter(c['type'] for c in accepted)),
                     'rejected_reason_counts':dict(rejected),'ambiguous_owned_face_ids':sorted(ambiguous),
                     'reference_labels_used':False}
