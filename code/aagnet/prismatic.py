"""Conservative straight-wall pockets, steps and rectangular through slots.

Finite face sweeps are checked against the solid. A bounding box alone never
proves a cavity. Bevelled, rounded, sloping and interacting walls abstain.
"""
from collections import Counter
from itertools import combinations

from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_IN, TopAbs_OUT
from OCP.gp import gp_Pnt, gp_Vec
from step_features import close, components, dot, norm, sub
from aagnet.compound import assert_void
from aagnet.edge_finishing import GeometryIndex, cross, unit

PRISMATIC_TYPES = {'rectangular_pocket','rectangular_through_slot',
                   'open_rectangular_step','prismatic_pocket','open_prismatic_step',
                   'complex_prismatic_cavity'}


def normal(index, i):
    n = index.records[i]['geometry']['surface_normal']
    return [-v for v in n] if index.records[i]['orientation']=='TopAbs_REVERSED' else n


def vertices(index, ids):
    return [q for i in ids for e in index.records[i]['edge_ids'] for q in index.points(e)]


def extent(points, direction):
    ts = [dot(p,direction) for p in points]
    return min(ts), max(ts)


def rectangle(index, ids, n):
    boundary=index.boundary(ids)
    if not boundary or any(index.edges[e].get('curve_type')!='Line' for e,j in boundary):
        return None
    points=[q for e,j in boundary for q in index.points(e)]
    first=index.points(boundary[0][0]); u=unit(sub(first[-1],first[0])); v=unit(cross(n,u))
    x0,x1=extent(points,u);y0,y1=extent(points,v)
    if min(x1-x0,y1-y0)<1e-5:
        return None
    if not close(sum(index.records[i]['area_mm2'] for i in ids),(x1-x0)*(y1-y0)):
        return None
    for e,j in boundary:
        qs=index.points(e)
        if not any(all(close(dot(q,d),t) for q in qs) for d,t in ((u,x0),(u,x1),(v,y0),(v,y1))):
            return None
    return {'length_mm':max(x1-x0,y1-y0),'width_mm':min(x1-x0,y1-y0),
            'in_plane_axes':[u,v],'projected_ranges_mm':[[x0,x1],[y0,y1]]}


def floor_cell(index, ids, plane_owner, excluded):
    n=normal(index,ids[0]); base=dot(index.records[ids[0]]['geometry']['point_mm'],n)
    boundary=index.boundary(ids)
    if any(index.edges[e].get('curve_type')!='Line' for e,j in boundary):
        raise ValueError('Floor has curved boundaries or intersecting features')
    walls={}; openings=[]; context=set()
    for e,j in boundary:
        if index.records[j]['surface_type']!='Plane' or abs(dot(normal(index,j),n))>1e-8:
            raise ValueError('Floor boundary lacks perpendicular planar support')
        group=plane_owner[j]
        lo,hi=extent(vertices(index,group),n)
        if close(lo,base) and hi>base+1e-5:
            key=tuple(group); walls.setdefault(key,[]).append(e)
        elif lo<base-1e-5 and hi>=base-1e-5:
            # A stock side may continue above the floor elsewhere on the part.
            # Only the actual floor edge needs to open into external void.
            for q in index.points(e)[1:-1]:
                inside=[q[k]+1e-4*n[k]-1e-4*normal(index,j)[k] for k in range(3)]
                outside=[q[k]+1e-4*n[k]+1e-4*normal(index,j)[k] for k in range(3)]
                if any(BRepClass3d_SolidClassifier(index.shape,gp_Pnt(*p),1e-7).State()!=TopAbs_OUT
                       for p in (inside,outside)):
                    raise ValueError('Open floor edge has obstructed space above it')
            openings.append(e); context.update(group)
        else:
            raise ValueError('Wall has mixed or unsupported axial levels')
    if not walls:
        raise ValueError('No rising cavity wall')
    depth=None; owned=set(ids); rim=set()
    for group,rails in walls.items():
        if set(group)&excluded:
            raise ValueError('Cavity wall already belongs to another verified feature')
        lo,hi=extent(vertices(index,group),n); height=hi-base
        if depth is not None and not close(depth,height):
            raise ValueError('Unequal wall heights require explicit multilevel composition')
        depth=height
        expected=sum(index.edges[e]['length_mm'] for e in rails)*height
        if not close(sum(index.records[i]['area_mm2'] for i in group),expected,max(1e-5,expected*1e-7)):
            raise ValueError('Wall is interrupted, shared or not the whole extruded floor edge')
        for i in group:index.material(i)
        for e,j in index.boundary(group):
            qs=index.points(e); ts=[dot(q,n) for q in qs]
            if all(close(t,hi) for t in ts):
                if index.records[j]['surface_type']!='Plane' or dot(normal(index,j),n)<1-1e-8:
                    raise ValueError('Wall rim is not an outward planar mouth')
                rim.add(j)
            elif all(close(t,base) for t in ts):
                if j not in ids:
                    raise ValueError('Wall floor has additional connections')
            elif j not in {k for g in walls for k in g}:
                # At an open step the wall may end at a stock side continuing down.
                if (index.records[j]['surface_type']!='Plane' or
                        abs(dot(normal(index,j),n))>1e-8 or
                        extent(vertices(index,[j]),n)[0]>base+1e-5):
                    raise ValueError('Wall has unsupported side connection')
                context.add(j)
        owned.update(group)
    # Sweep the exact trimmed floor (including islands), never its rectangular box.
    for i in ids:
        index.material(i)
        sweep=BRepPrimAPI_MakePrism(index.faces[i],gp_Vec(*[depth*x for x in n])).Shape()
        assert_void(index.shape,sweep,index.records[i]['area_mm2']*depth)
    rect=rectangle(index,ids,n)
    kind=('open_rectangular_step' if openings else 'rectangular_pocket') if rect else (
          'open_prismatic_step' if openings else 'prismatic_pocket')
    return {'type':kind,'face_ids':sorted(owned),'context_face_ids':sorted((rim|context)-owned),
        'component_roles':{'floor':ids,'walls':sorted(owned-set(ids))},
        'geometry':{'opening_direction':n,'floor_level_mm':base,'depth_mm':depth,
                    'floor_area_mm2':sum(index.records[i]['area_mm2'] for i in ids),
                    'nominal_void_volume_mm3':sum(index.records[i]['area_mm2'] for i in ids)*depth,
                    'open_boundary_edge_ids':sorted(openings),'rectangular_dimensions':rect,
                    'dimensions_source':'computed_from_geometry',
                    'scope':'Exact straight planar-wall cell; not machining history or stock selection.'}}


def through_rectangles(index, plane_groups, excluded):
    """Four inward-facing rectangular walls, two complete planar open rims."""
    usable=[g for g in plane_groups if not set(g)&excluded]; found=[]
    # Candidate orientation follows an actual shared straight edge, not world Z.
    hypotheses=set()
    for group in usable:
        for e,j in index.boundary(group):
            if index.edges[e].get('curve_type')!='Line' or index.records[j]['surface_type']!='Plane':continue
            a=normal(index,group[0]);b=normal(index,j)
            if abs(dot(a,b))>1e-8:continue
            n=unit(cross(a,b)); _,n=_canonical(n)
            hypotheses.add(tuple(round(v,9) for v in n))
    for n in sorted(hypotheses):
        walls=[g for g in usable if abs(dot(normal(index,g[0]),n))<1e-8]
        owner={i:k for k,g in enumerate(walls) for i in g}
        graph={k:{owner[j] for i in g for j in index.neighbors[i] if j in owner and owner[j]!=k}
               for k,g in enumerate(walls)}
        for cycle in components(set(graph),graph):
            if len(cycle)!=4 or any(len(graph[k])!=2 for k in cycle):continue
            gs=[walls[k] for k in cycle]; ns=[normal(index,g[0]) for g in gs]
            # Exactly two opposing pairs, with their material normals pointing into the opening.
            pairs=[(a,b) for a,b in combinations(range(4),2) if dot(ns[a],ns[b])<-1+1e-8]
            if len(pairs)!=2 or len({i for p in pairs for i in p})!=4:continue
            a,b=pairs[0];c,d=pairs[1]; u=ns[a];v=ns[c]
            if abs(dot(u,v))>1e-8:continue
            x0=dot(index.records[gs[a][0]]['geometry']['point_mm'],u)
            x1=dot(index.records[gs[b][0]]['geometry']['point_mm'],u)
            y0=dot(index.records[gs[c][0]]['geometry']['point_mm'],v)
            y1=dot(index.records[gs[d][0]]['geometry']['point_mm'],v)
            if min(x1-x0,y1-y0)<1e-5:continue # Convex outside walls rejected.
            ranges=[extent(vertices(index,g),n) for g in gs];lo,hi=ranges[0]
            if hi-lo<1e-5 or any(not close(x,lo) or not close(y,hi) for x,y in ranges):continue
            ids={i for g in gs for i in g};rim=set()
            try:
                for k,g in enumerate(gs):
                    expected=(y1-y0 if k in (a,b) else x1-x0)*(hi-lo)
                    if not close(sum(index.records[i]['area_mm2'] for i in g),expected):
                        raise ValueError('Through slot wall is not complete')
                    for i in g:index.material(i)
                for e,j in index.boundary(ids):
                    ts=[dot(q,n) for q in index.points(e)]
                    if not (all(close(t,lo) for t in ts) or all(close(t,hi) for t in ts)):
                        raise ValueError('Through slot has an unexpected boundary')
                    if index.records[j]['surface_type']!='Plane' or abs(dot(normal(index,j),n))<1-1e-8:
                        raise ValueError('Through slot rim is not planar')
                    rim.add(j)
                def p(x,y,z):return [x*u[j]+y*v[j]+z*n[j] for j in range(3)]
                for z in (lo,hi):
                    center=p((x0+x1)/2,(y0+y1)/2,z)
                    for j in rim:
                        if close(dot(index.records[j]['geometry']['point_mm'],n),z) and BRepClass_FaceClassifier(
                                index.faces[j],gp_Pnt(*center),1e-7).State()!=TopAbs_OUT:
                            raise ValueError('Through slot is capped')
                    outside=p((x0+x1)/2,(y0+y1)/2,z+(-1e-4 if z==lo else 1e-4))
                    if BRepClass3d_SolidClassifier(index.shape,gp_Pnt(*outside),1e-7).State()!=TopAbs_OUT:
                        raise ValueError('Through opening blocked beyond rim')
                poly=BRepBuilderAPI_MakePolygon()
                for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1)):poly.Add(gp_Pnt(*p(x,y,lo)))
                poly.Close(); face=BRepBuilderAPI_MakeFace(poly.Wire()).Face()
                tool=BRepPrimAPI_MakePrism(face,gp_Vec(*[(hi-lo)*x for x in n])).Shape()
                assert_void(index.shape,tool,(x1-x0)*(y1-y0)*(hi-lo))
                found.append({'type':'rectangular_through_slot','face_ids':sorted(ids),'context_face_ids':sorted(rim),
                    'component_roles':{'walls':sorted(ids)},'geometry':{'axis_direction':list(n),
                        'length_mm':max(x1-x0,y1-y0),'width_mm':min(x1-x0,y1-y0),'through_depth_mm':hi-lo,
                        'dimensions_source':'computed_from_geometry'}})
            except (ValueError,RuntimeError):continue
    return found


def _canonical(n):
    from step_features import canonical_axis
    return canonical_axis([0,0,0],n)


def open_through_slots(index, plane_groups, excluded):
    """Two opposing complete walls; optional end wall, both depth rims open."""
    found=[];usable=[g for g in plane_groups if not set(g)&excluded]
    owner={i:g for g in plane_groups for i in g}
    for ga,gb in combinations(usable,2):
        w=normal(index,ga[0])
        if dot(w,normal(index,gb[0]))>-1+1e-8:continue
        y0=dot(index.records[ga[0]]['geometry']['point_mm'],w)
        y1=dot(index.records[gb[0]]['geometry']['point_mm'],w)
        if y1-y0<1e-5:continue
        rect=rectangle(index,ga,w)
        if rect is None or rectangle(index,gb,w) is None:continue
        for n in rect['in_plane_axes']:
            u=unit(cross(w,n))
            x0,x1=extent(vertices(index,ga),u);lo,hi=extent(vertices(index,ga),n)
            bx0,bx1=extent(vertices(index,gb),u);blo,bhi=extent(vertices(index,gb),n)
            if not all(close(a,b) for a,b in ((x0,bx0),(x1,bx1),(lo,blo),(hi,bhi))):continue
            ids=set(ga+gb);rim=set();end_walls=set()
            try:
                for group in (ga,gb):
                    for e,j in index.boundary(group):
                        qs=index.points(e)
                        if index.records[j]['surface_type']!='Plane':
                            raise ValueError('Open through slot has curved rim')
                        if all(close(dot(q,n),lo) for q in qs) or all(close(dot(q,n),hi) for q in qs):
                            if abs(dot(normal(index,j),n))<1-1e-8:
                                raise ValueError('Depth rim is not planar and perpendicular')
                            rim.add(j)
                        elif all(close(dot(q,u),x0) for q in qs) or all(close(dot(q,u),x1) for q in qs):
                            if abs(dot(normal(index,j),u))<1-1e-8:
                                raise ValueError('Slot end is not perpendicular')
                            rim.add(j)
                        else:raise ValueError('Open through slot has interrupted wall')
                def p(x,y,z):return [x*u[k]+y*w[k]+z*n[k] for k in range(3)]
                for z in (lo,hi):
                    center=p((x0+x1)/2,(y0+y1)/2,z)
                    if any(BRepClass_FaceClassifier(index.faces[j],gp_Pnt(*center),1e-7).State()!=TopAbs_OUT
                           for j in rim if abs(dot(normal(index,j),n))>1-1e-8):
                        raise ValueError('Through slot has a floor or cap')
                    q=p((x0+x1)/2,(y0+y1)/2,z+(-1e-4 if z==lo else 1e-4))
                    if BRepClass3d_SolidClassifier(index.shape,gp_Pnt(*q),1e-7).State()!=TopAbs_OUT:
                        raise ValueError('Through slot rim is blocked')
                closed_ends=0
                for x in (x0,x1):
                    center=p(x,(y0+y1)/2,(lo+hi)/2)
                    caps=[j for j in rim if abs(dot(normal(index,j),u))>1-1e-8 and
                          close(dot(index.records[j]['geometry']['point_mm'],u),x) and
                          BRepClass_FaceClassifier(index.faces[j],gp_Pnt(*center),1e-7).State()==TopAbs_IN]
                    if caps:
                        capids={i for j in caps for i in owner[j]}
                        if capids & excluded or not close(sum(index.records[i]['area_mm2'] for i in capids),(y1-y0)*(hi-lo)):
                            raise ValueError('Slot end wall shared or incomplete')
                        end_walls.update(capids);closed_ends+=1
                if closed_ends==2:continue # Four-wall rectangles are handled separately.
                ids.update(end_walls)
                for i in ids:index.material(i)
                poly=BRepBuilderAPI_MakePolygon()
                for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1)):poly.Add(gp_Pnt(*p(x,y,lo)))
                poly.Close();face=BRepBuilderAPI_MakeFace(poly.Wire()).Face()
                tool=BRepPrimAPI_MakePrism(face,gp_Vec(*[(hi-lo)*v for v in n])).Shape()
                assert_void(index.shape,tool,(x1-x0)*(y1-y0)*(hi-lo))
                found.append({'type':'rectangular_through_slot','face_ids':sorted(ids),
                    'context_face_ids':sorted(rim-ids),'component_roles':{'walls':sorted(ids)},
                    'geometry':{'axis_direction':n,'length_mm':x1-x0,'width_mm':y1-y0,
                        'through_depth_mm':hi-lo,'open_end_count':2-closed_ends,
                        'dimensions_source':'computed_from_geometry'}})
            except (ValueError,RuntimeError):continue
    return found


def discover(data, shape, excluded=()):
    index=GeometryIndex(data,shape);excluded=set(excluded);failures={};found=[]
    planes={i for i,f in index.records.items() if f['surface_type']=='Plane'}
    groups=components(planes,index.neighbors,lambda a,b:index.key(a)==index.key(b))
    owner={i:g for g in groups for i in g}
    for ids in groups:
        if set(ids)&excluded:continue
        try:found.append(floor_cell(index,ids,owner,excluded))
        except (ValueError,RuntimeError) as error:failures[','.join(map(str,ids))]=str(error)
    # A single L-step admits two equally valid approach directions. Preserve
    # both dimensions; do not let iteration order invent a machining depth.
    variants={}
    for c in found:variants.setdefault((c['type'],tuple(c['face_ids'])),[]).append(c)
    found=[]
    for (kind,ids),views in variants.items():
        if len(views)==1:
            found.extend(views);continue
        found.append({'type':kind,'face_ids':list(ids),
            'context_face_ids':sorted({i for c in views for i in c['context_face_ids']}),
            'component_roles':{'floor':[],'walls':[],'step_faces':list(ids)},
            'geometry':{'opening_direction':None,'depth_mm':None,
                'orientation_alternatives':[{'floor_face_ids':c['component_roles']['floor'],
                                             **c['geometry']} for c in views],
                'dimensions_source':'computed_from_geometry',
                'scope':'Geometric step with multiple valid access directions; machining depth needs setup selection.'}})
    # Compose only independently validated cells which meet at a floor/rim.
    graph={k:set() for k in range(len(found))}
    for a,ca in enumerate(found):
        for b in range(a):
            cb=found[b]
            if ca['geometry']['opening_direction'] is None or cb['geometry']['opening_direction'] is None:continue
            if dot(ca['geometry']['opening_direction'],cb['geometry']['opening_direction'])<1-1e-8:continue
            if (set(ca['component_roles']['floor']) & set(cb['context_face_ids']) or
                    set(cb['component_roles']['floor']) & set(ca['context_face_ids'])):
                graph[a].add(b);graph[b].add(a)
    composed=[]
    for cell_ids in components(set(graph),graph):
        cells=[found[k] for k in cell_ids]
        if len(cells)==1:composed.extend(cells);continue
        ids={i for c in cells for i in c['face_ids']}
        # Never swallow a cell with overlapping ownership.
        if sum(len(c['face_ids']) for c in cells)!=len(ids):continue
        composed.append({'type':'complex_prismatic_cavity','face_ids':sorted(ids),
            'context_face_ids':sorted({i for c in cells for i in c['context_face_ids']}-ids),
            'component_roles':{'floors':sorted(i for c in cells for i in c['component_roles']['floor']),
                               'walls':sorted(i for c in cells for i in c['component_roles']['walls'])},
            'geometry':{'cells':[{'type':c['type'],'face_ids':c['face_ids'],**c['geometry']} for c in cells],
                'dimensions_source':'computed_from_geometry','scope':'Connected exact planar extrusion cells; no arbitrary freeform cavity inference.'}})
    composed+=through_rectangles(index,groups,excluded|{i for c in composed for i in c['face_ids']})
    slots=open_through_slots(index,groups,excluded)
    for slot in slots:
        alternatives=[c for c in composed if c['type'] in ('open_rectangular_step','open_prismatic_step') and
                      set(c['face_ids'])==set(slot['face_ids'])]
        if alternatives:
            slot['geometry']['alternative_step_views']=[c['geometry'] for c in alternatives]
            composed=[c for c in composed if c not in alternatives]
    composed+=slots
    unique={}
    for c in composed:
        key=(c['type'],tuple(c['face_ids']))
        if key in unique and c['type']=='rectangular_through_slot':
            old=unique[key]
            if 'orientation_alternatives' not in old['geometry']:
                old['geometry']={'axis_direction':None,'length_mm':None,'through_depth_mm':None,
                    'width_mm':c['geometry']['width_mm'],
                    'orientation_alternatives':[dict(old['geometry'])],
                    'dimensions_source':'computed_from_geometry',
                    'scope':'Multiple through directions; setup-specific depth is unspecified.'}
            old['geometry']['orientation_alternatives'].append(dict(c['geometry']))
        else:unique[key]=c
    candidates=list(unique.values())
    counts=Counter(i for c in candidates for i in c['face_ids']);ambiguous={i for i,n in counts.items() if n>1}
    accepted=[c for c in candidates if not set(c['face_ids'])&ambiguous]
    return sorted(accepted,key=lambda c:min(c['face_ids'])),{'accepted_counts':dict(Counter(c['type'] for c in accepted)),
        'rejection_reasons_by_geometry_face_group':failures,'ambiguous_owned_face_ids':sorted(ambiguous),
        'reference_labels_used':False,'scope':'Straight planar walls and planar cells; curved/sloped/filleted interacting walls remain reviewable.'}
