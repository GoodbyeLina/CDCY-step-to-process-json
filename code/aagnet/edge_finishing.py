"""Conservative analytic fillet/bevel discovery, without review labels or sizes."""
from collections import Counter
from itertools import combinations
import math

from OCP.BRepAdaptor import BRepAdaptor_Surface,BRepAdaptor_Curve,BRepAdaptor_Curve2d
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.TopAbs import TopAbs_FACE,TopAbs_EDGE,TopAbs_IN,TopAbs_OUT
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt
from extract_step import mapped,xyz
from step_features import canonical_axis,close,components,conical_chamfer_geometry,dot,norm,sub

FINISH_TYPES={'internal_fillet','external_fillet','planar_chamfer','conical_chamfer'}


def cross(a,b):
    return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]


def unit(v):
    length=norm(v)
    if length<1e-10:
        raise ValueError('Degenerate direction')
    return [x/length for x in v]


def angle(a,b):
    return math.acos(max(-1.,min(1.,dot(unit(a),unit(b)))))


class GeometryIndex:
    def __init__(self,data,shape):
        self.data=data;self.shape=shape
        self.records={f['id']:f for f in data['faces']}
        self.edges={e['id']:e for e in data['edges']}
        fm=mapped(shape,TopAbs_FACE);em=mapped(shape,TopAbs_EDGE)
        self.faces={i:TopoDS.Face_s(fm.FindKey(i)) for i in self.records}
        self.edge_shapes={i:TopoDS.Edge_s(em.FindKey(i)) for i in self.edges}
        self.surfaces={i:BRepAdaptor_Surface(f,True) for i,f in self.faces.items()}
        self.neighbors={i:set(f['adjacent_face_ids']) for i,f in self.records.items()}
        self.material_cache={}

    def normal(self,fid,u,v):
        props=BRepLProp_SLProps(self.surfaces[fid],u,v,1,1e-9)
        if not props.IsNormalDefined():
            raise ValueError('Undefined surface normal')
        n=xyz(props.Normal())
        return [-x for x in n] if self.records[fid]['orientation']=='TopAbs_REVERSED' else n

    def material(self,fid):
        if fid in self.material_cache:
            return self.material_cache[fid]
        surf=self.surfaces[fid]
        u0,u1,v0,v1=surf.FirstUParameter(),surf.LastUParameter(),surf.FirstVParameter(),surf.LastVParameter()
        if not all(math.isfinite(x) and abs(x)<1e50 for x in (u0,u1,v0,v1)):
            raise ValueError('Unbounded surface parameters')
        epsilon=max(1e-5,20*self.records[fid]['kernel_tolerance_mm'])
        if epsilon>1e-3:
            raise ValueError('Surface tolerance too large for reliable side probes')
        votes=Counter()
        for fu in (.1,.3,.5,.7,.9):
            for fv in (.1,.3,.5,.7,.9):
                u=u0+(u1-u0)*fu;v=v0+(v1-v0)*fv;p=surf.Value(u,v)
                if BRepClass_FaceClassifier(self.faces[fid],p,1e-7).State()!=TopAbs_IN:
                    continue
                q=xyz(p);n=self.normal(fid,u,v)
                plus=BRepClass3d_SolidClassifier(self.shape,gp_Pnt(*[q[j]+epsilon*n[j] for j in range(3)]),1e-7).State()
                minus=BRepClass3d_SolidClassifier(self.shape,gp_Pnt(*[q[j]-epsilon*n[j] for j in range(3)]),1e-7).State()
                votes['consistent' if plus==TopAbs_OUT and minus==TopAbs_IN else 'ambiguous']+=1
        if votes['consistent']<3 or votes['ambiguous']:
            raise ValueError('Face normal/material side check failed')
        self.material_cache[fid]={'sample_counts':dict(votes),'offset_mm':epsilon}
        return self.material_cache[fid]

    def points(self,eid):
        c=BRepAdaptor_Curve(self.edge_shapes[eid]);a,b=c.FirstParameter(),c.LastParameter()
        return [xyz(c.Value(a+(b-a)*f)) for f in (0,.2,.4,.6,.8,1)]

    def boundary(self,ids):
        owned=set(ids);result=[]
        for eid in sorted({e for i in ids for e in self.records[i]['edge_ids']}):
            if self.edges[eid]['degenerated']:
                continue
            external=set(self.edges[eid]['face_ids'])-owned
            if not external: # internal split or periodic seam
                continue
            if len(external)!=1 or len(self.edges[eid]['face_ids'])!=2:
                raise ValueError('Non-manifold or ambiguous feature boundary')
            result.append((eid,next(iter(external))))
        return result

    def key(self,fid):
        s=self.surfaces[fid];kind=self.records[fid]['surface_type']
        if kind=='Plane':
            n=xyz(s.Plane().Axis().Direction());_,n=canonical_axis([0,0,0],n)
            values=[*n,dot(n,xyz(s.Plane().Location()))]
        elif kind=='Cylinder':
            c=s.Cylinder();p,d=canonical_axis(xyz(c.Location()),xyz(c.Axis().Direction()))
            values=[*p,*d,c.Radius()]
        elif kind=='Cone':
            c=s.Cone();_,d=canonical_axis([0,0,0],xyz(c.Axis().Direction()))
            values=[*xyz(c.Apex()),*d,abs(c.SemiAngle())]
        else:
            return (kind,fid)
        return (kind,self.records[fid]['orientation'],*(round(x,6) for x in values))

    def tangent(self,eid,a,b):
        ca=BRepAdaptor_Curve2d(self.edge_shapes[eid],self.faces[a])
        cb=BRepAdaptor_Curve2d(self.edge_shapes[eid],self.faces[b])
        tolerance=max(1e-5,5*self.edges[eid]['kernel_tolerance_mm'])
        for f in (.15,.35,.5,.65,.85):
            ua=ca.Value(ca.FirstParameter()+(ca.LastParameter()-ca.FirstParameter())*f)
            ub=cb.Value(cb.FirstParameter()+(cb.LastParameter()-cb.FirstParameter())*f)
            if norm(sub(xyz(self.surfaces[a].Value(ua.X(),ua.Y())),xyz(self.surfaces[b].Value(ub.X(),ub.Y()))))>tolerance:
                return False
            if dot(self.normal(a,ua.X(),ua.Y()),self.normal(b,ub.X(),ub.Y()))<1-1e-8:
                return False
        return True


def fillet(index,ids):
    records=index.records;first=records[ids[0]];g=first['geometry'];r=g['radius_mm']
    p,d=canonical_axis(g['axis_point_mm'],g['axis_direction'])
    ts=[dot(q,d) for i in ids for q in records[i]['geometry']['axial_endpoints_mm']]
    lo,hi=min(ts),max(ts);span=hi-lo;area=sum(records[i]['area_mm2'] for i in ids)
    if span<=1e-5 or area>=2*math.pi*r*span-1e-5:
        raise ValueError('Full cylinder is not a two-support fillet')
    rails={}
    for eid,mate in index.boundary(ids):
        e=index.edges[eid]
        if e.get('curve_type')!='Line' or records[mate]['surface_type'] not in ('Plane','Cylinder'):
            continue
        points=index.points(eid)
        if abs(dot(unit(sub(points[-1],points[0])),d))<1-1e-8:
            continue
        owner=next(i for i in e['face_ids'] if i in ids)
        if not index.tangent(eid,owner,mate):
            continue
        key=index.key(mate);rail=rails.setdefault(key,{'faces':set(),'edges':[],'ts':[],'point':points[0]})
        rail['faces'].add(mate);rail['edges'].append(eid);rail['ts'].extend(dot(q,d) for q in points)
    if len(rails)!=2:
        raise ValueError('Fillet needs two distinct tangent longitudinal supports')
    a,b=rails.values()
    overlap=min(max(a['ts']),max(b['ts']))-max(min(a['ts']),min(b['ts']))
    if overlap<=1e-5:
        raise ValueError('Fillet tangent rails do not overlap axially')
    radial=lambda q:unit(sub(q,[p[j]+dot(q,d)*d[j] for j in range(3)]))
    ra,rb=radial(a['point']),radial(b['point']);sweep=angle(ra,rb)
    if not math.radians(1)<sweep<math.pi-1e-8:
        raise ValueError('Fillet support sweep is ambiguous or unsupported')
    if not r*sweep*overlap-1e-4<=area<=r*sweep*span+1e-4:
        raise ValueError('Fillet area disagrees with its tangent rails and axial range')
    for i in ids:
        index.material(i)
        for eid in records[i]['edge_ids']:
            if index.edges[eid]['degenerated']:continue
            if any(angle(ra,radial(q))+angle(radial(q),rb)>sweep+1e-4 for q in index.points(eid)):
                raise ValueError('Cylinder patch extends outside the tangent fillet sector')
    kind='internal_fillet' if first['orientation']=='TopAbs_REVERSED' else 'external_fillet'
    return {'type':kind,'face_ids':ids,'context_face_ids':sorted(a['faces']|b['faces']),
        'component_roles':{'rounded_wall':ids},'geometry':{'radius_mm':r,'axis_point_mm':p,'axis_direction':d,
            'axial_span_mm':span,'tangent_core_span_mm':overlap,'angular_sweep_deg':math.degrees(sweep),
            'tangent_support_face_ids':sorted(a['faces']|b['faces']),
            'tangent_boundary_edge_ids':sorted(a['edges']+b['edges']),
            'dimension_note':'Axial face extent, not tool travel or a design annotation.'}}


def conical_chamfer(index,ids):
    parts=[conical_chamfer_geometry(index.data,index.shape,i) for i in ids]
    g=parts[0]
    for part in parts[1:]:
        for key in ('axial_setback_mm','radial_setback_mm','chamfer_angle_deg'):
            if not close(part[key],g[key]):raise ValueError('Conical bevel patches have different extents')
        if any(not close(a,b) for a,b in zip(part['radius_bounds_mm'],g['radius_bounds_mm'])):
            raise ValueError('Conical bevel patches have different radii')
    planes=set();cylinders={i for part in parts for i in part['adjacent_cylindrical_face_ids']}
    for eid,mate in index.boundary(ids):
        f=index.records[mate]
        if f['surface_type']=='Plane' and abs(dot(f['geometry']['surface_normal'],g['axis_direction']))>1-1e-8 and index.edges[eid].get('curve_type')=='Circle':
            planes.add(mate)
    if not planes or not cylinders:
        raise ValueError('Conical bevel needs an axial cylinder and perpendicular planar rim')
    for i in ids:index.material(i)
    return {'type':'conical_chamfer','face_ids':ids,'context_face_ids':sorted(planes|cylinders),
        'component_roles':{'bevel_strip':ids},'geometry':{**g,'adjacent_cylindrical_face_ids':sorted(cylinders),
            'planar_rim_face_ids':sorted(planes)}}


def plane_chamfer(index,ids):
    f=index.records[ids[0]];normal=f['geometry']['surface_normal'];boundary=index.boundary(ids)
    supports={}
    for eid,mate in boundary:
        other=index.records[mate]
        if other['surface_type']!='Plane' or index.edges[eid].get('curve_type')!='Line':continue
        n=other['geometry']['surface_normal']
        cosine=abs(dot(normal,n))
        if not 1e-6<cosine<1-1e-6:continue
        row=supports.setdefault(index.key(mate),{'normal':n,'point':other['geometry']['point_mm'],'faces':set(),'edges':[]})
        row['faces'].add(mate);row['edges'].append(eid)
    hypotheses=[]
    for a,b in combinations(supports.values(),2):
        n1,n2=a['normal'],b['normal'];direction=cross(n1,n2)
        if norm(direction)<1e-6:continue
        d=unit(direction)
        if abs(dot(normal,d))>1e-8:continue
        pa=[q for eid in a['edges'] for q in index.points(eid)]
        pb=[q for eid in b['edges'] for q in index.points(eid)]
        if any(abs(dot(unit(sub(index.points(eid)[-1],index.points(eid)[0])),d))<1-1e-8 for eid in a['edges']+b['edges']):continue
        w=unit(cross(normal,d));wa=sum(dot(q,w) for q in pa)/len(pa);wb=sum(dot(q,w) for q in pb)/len(pb)
        if abs(wa-wb)<1e-5:continue
        if any(abs(dot(q,w)-v)>1e-5 for points,v in ((pa,wa),(pb,wb)) for q in points):continue
        ta=[dot(q,d) for q in pa];tb=[dot(q,d) for q in pb]
        lower=max(min(ta),min(tb));upper=min(max(ta),max(tb))
        if upper-lower<=1e-5:continue
        rail_edges=set(a['edges']+b['edges']);points=[];valid=True
        for eid,_ in boundary:
            qs=index.points(eid);points.extend(qs)
            if any(not min(wa,wb)-1e-5<=dot(q,w)<=max(wa,wb)+1e-5 for q in qs):valid=False;break
            if eid not in rail_edges and not (all(dot(q,d)<=lower+1e-5 for q in qs) or all(dot(q,d)>=upper-1e-5 for q in qs)):
                valid=False;break
        if not valid:continue
        span=max(dot(q,d) for q in points)-min(dot(q,d) for q in points)
        area=sum(index.records[i]['area_mm2'] for i in ids);width=abs(wa-wb)
        if not width*(upper-lower)-1e-4<=area<=width*span+1e-4:continue
        # Find the virtual sharp intersection at the same axial station as each rail.
        det=dot(n1,cross(n2,d));setbacks=[]
        for contact in (pa[0],pb[0]):
            constants=[dot(n1,a['point']),dot(n2,b['point']),dot(d,contact)]
            vectors=[cross(n2,d),cross(d,n1),cross(n1,n2)]
            corner=[sum(c*v[j] for c,v in zip(constants,vectors))/det for j in range(3)]
            setbacks.append(norm(sub(contact,corner)))
        if min(setbacks)<=1e-5:continue
        # A large stock/ramp face between two small edge bevels has the same
        # infinite-plane pattern. Require each proposed parent to retain at
        # more than the corresponding setback as transverse face extent. This is
        # a conservative support-scale gate, not a claim about design intent.
        support_widths=[]
        for row,contact in ((a,pa[0]),(b,pb[0])):
            transverse=unit(cross(row['normal'],d))
            support_points=[q for i in row['faces'] for eid in index.records[i]['edge_ids']
                            if not index.edges[eid]['degenerated'] for q in index.points(eid)]
            support_widths.append(max(abs(dot(sub(q,contact),transverse)) for q in support_points))
        if any(s+1e-5>=w for s,w in zip(setbacks,support_widths)):continue
        c_size=setbacks[0] if abs(dot(n1,n2))<1e-8 and close(*setbacks) else None
        hypotheses.append({'type':'planar_chamfer','face_ids':ids,'context_face_ids':sorted(a['faces']|b['faces']),
            'component_roles':{'bevel_strip':ids},'geometry':{'setback_a_mm':setbacks[0],'setback_b_mm':setbacks[1],
                'c_size_mm':c_size,'angle_to_support_a_deg':math.degrees(math.acos(abs(dot(normal,n1)))),
                'angle_to_support_b_deg':math.degrees(math.acos(abs(dot(normal,n2)))),
                'strip_width_mm':width,'axial_span_mm':span,'verified_core_span_mm':upper-lower,
                'support_available_widths_mm':support_widths,'support_scale_policy':'setback is strictly smaller than retained parent width',
                'edge_direction':d,'support_a_face_ids':sorted(a['faces']),'support_b_face_ids':sorted(b['faces']),
                'boundary_rail_edge_ids':sorted(rail_edges),
                'dimension_note':'Geometric bevel between two planes; feature intent and tool travel not inferred.'}})
    if len(hypotheses)!=1:
        raise ValueError('Planar bevel lacks a unique pair of bounded supporting rails')
    for i in ids:index.material(i)
    return hypotheses[0]


def discover(data,shape,excluded):
    index=GeometryIndex(data,shape);found=[];rejected=Counter();failures={}
    eligible={i for i in index.records if i not in excluded and index.records[i]['surface_type'] in ('Cylinder','Cone','Plane')}
    groups=components(eligible,index.neighbors,lambda a,b:index.key(a)==index.key(b))
    for ids in groups:
        kind=index.records[ids[0]]['surface_type']
        try:
            candidate={'Cylinder':fillet,'Cone':conical_chamfer,'Plane':plane_chamfer}[kind](index,ids)
        except (ValueError,RuntimeError) as error:
            rejected[kind]+=1;failures[','.join(map(str,ids))]=str(error);continue
        candidate['geometry'].update(dimensions_source='computed_from_geometry',
            semantic_scope='Analytic geometric transition only; no machining history or design tolerances inferred.')
        candidate['material_evidence']={str(i):index.material(i) for i in ids}
        found.append(candidate)
    return sorted(found,key=lambda f:(min(f['face_ids']),f['type'])),{
        'accepted_counts':dict(Counter(f['type'] for f in found)),'rejected_group_counts':dict(rejected),
        'rejection_reasons_by_geometry_face_group':failures,'reference_labels_used':False,
        'scope':'Cylindrical two-support fillets, planar two-support bevels, conical cylinder/plane bevels; other surfaces remain reviewable.'}
