"""Rebuild a reviewed, axis-aligned prismatic bracket from CDCY geometry JSON.

The builder reads only the JSON, never the STEP referred to by its metadata.
Supported profile: straight sides and one through internal quarter round.
Supported cuts: round and obround through holes along the coordinate axes.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import tempfile

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.gp import gp_Pnt, gp_Vec


def require(ok, message):
    if not ok:
        raise ValueError(message)


def axis(v):
    k = max(range(3), key=lambda i: abs(v[i]))
    require(abs(abs(v[k])-1) < 1e-8 and all(abs(v[i]) < 1e-8 for i in range(3) if i != k),
            'Expected coordinate-aligned unit axis')
    return k


def point(v):
    return tuple(round(t, 9) for t in v)


def offset(p, i, distance):
    q = list(p)
    q[i] += distance
    return point(q)


def prism(segments, k, length):
    # Each segment is a pair of endpoints or a three-point circular arc.
    wire = BRepBuilderAPI_MakeWire()
    for segment in segments:
        pts = [gp_Pnt(*p) for p in segment]
        if len(pts) == 2:
            edge = BRepBuilderAPI_MakeEdge(*pts)
        else:
            edge = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(*pts).Value())
        wire.Add(edge.Edge())
        require(wire.IsDone(), 'Disconnected cross-section')
    require(wire.Wire().Closed(), 'Open section')
    face = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(*offset((0,0,0), k, length))).Shape()


def blank(data, features, fillet):
    g = fillet['geometry']
    k = axis(g['axis_direction'])
    box = data['overall']['axis_aligned_bbox_mm']
    lo, hi = point(box['min']), point(box['max'])
    length = hi[k]-lo[k]
    require(abs(g['axial_span_mm']-length) < 1e-6, 'Fillet does not span the bracket')
    owned = {i for f in features for i in f['face_ids']}
    sides, caps = [], []
    for f in data['faces']:
        if f['id'] in owned:
            continue
        require(f['surface_type']=='Plane', 'Unsupported exterior surface')
        start, end = (point(f['bbox_mm'][key]) for key in ('min','max'))
        if axis(f['geometry']['surface_normal']) == k:
            caps.append(start[k])
            continue
        require(start[k]==lo[k] and end[k]==hi[k], 'Exterior wall is not full thickness')
        sides.append((start, offset(end,k,-length)))
    require(sorted(caps)==[lo[k],hi[k]], 'Expected two planar end faces')
    # Chain the trimmed side segments. The two unmatched ends delimit the fillet.
    degree = Counter(p for side in sides for p in side)
    ends = [p for p,n in degree.items() if n==1]
    require(len(ends)==2 and max(degree.values())==2, 'Ambiguous exterior boundary')
    a,b = ends
    center = list(point(g['axis_point_mm']))
    center[k] = lo[k]
    r = g['radius_mm']
    require(all(abs(math.dist(p,center)-r)<1e-6 for p in ends)
            and abs(math.dist(a,b)-math.sqrt(2)*r)<1e-6, 'Inconsistent fillet tangencies')
    middle = tuple(c+(x+y-2*c)/math.sqrt(2) for c,x,y in zip(center,a,b))
    section = [(a,middle,b)]
    while sides:
        p = section[-1][-1]
        matches = [pair for pair in sides if p in pair]
        require(len(matches)==1, 'Missing or ambiguous next side')
        pair = matches[0]
        sides.remove(pair)
        section.append(pair if pair[0]==p else pair[::-1])
    return prism(section,k,length)


def cutter(feature, faces):
    g = feature['geometry']
    k = axis(g['axis_direction'])
    a,b = sorted(map(point,g['axial_endpoints_mm']),key=lambda p:p[k])
    require(abs(b[k]-a[k]-g['depth_mm'])<1e-6 and g['end_conditions']==['open','open'],
            'Expected a complete through cut')
    # Extend both ends beyond the wall to avoid coplanar Boolean boundaries.
    p = offset(a,k,-0.1)
    length = b[k]-a[k]+0.2
    walls = [faces[i] for i in feature['face_ids'] if faces[i]['surface_type']=='Cylinder']
    if feature['type']=='through_hole':
        r = g['diameter_mm']/2
        i,j = [n for n in range(3) if n!=k]
        # Preserve the split between two semi-cylindrical walls where possible.
        if walls and walls[0]['bbox_mm']['size'][i] > walls[0]['bbox_mm']['size'][j]:
            i,j = j,i
        u,v = offset(p,j,r), offset(p,j,-r)
        return prism([(u,offset(p,i,r),v),(v,offset(p,i,-r),u)],k,length)
    i = axis(g['length_direction'])
    require(i!=k, 'Slot axis parallel to cut')
    j = 3-i-k
    r, half = g['width_mm']/2, g['straight_length_mm']/2
    require(half>0 and abs(2*(half+r)-g['overall_length_mm'])<1e-6, 'Invalid slot')
    segments = []
    for sign in (1,-1):
        c = offset(p,i,sign*half)
        tip = offset(c,i,sign*r)
        u,v = offset(c,j,sign*r), offset(c,j,-sign*r)
        count = sum(abs(w['geometry']['axis_point_mm'][i]-c[i])<1e-6 for w in walls)
        require(count in (1,2), 'Unsupported end wall split')
        if count==2:
            dr = sign*r/math.sqrt(2)
            q = offset(c,i,dr)
            segments.extend([(u,offset(q,j,dr),tip),(tip,offset(q,j,-dr),v)])
        else:
            segments.append((u,tip,v))
        segments.append((v,offset(v,i,-2*sign*half)))
    return prism(segments,k,length)


def build(data):
    require(data['units']['length']=='mm', 'Only millimetres are supported')
    features = data['manufacturing']['features']
    faces = {f['id']:f for f in data['faces']}
    for f in features:
        require(f['status'] in ('human_confirmed','geometry_checks_passed','validated_simple_geometry')
                and f['type'] in ('internal_fillet','through_hole','through_obround_slot'),
                'Unsupported or unresolved feature '+f['id'])
    rounds = [f for f in features if f['type']=='internal_fillet']
    require(len(rounds)==1, 'Expected one internal fillet')
    shape = blank(data,features,rounds[0])
    for f in features:
        if f['type']=='internal_fillet':
            continue
        op = BRepAlgoAPI_Cut(shape,cutter(f,faces))
        require(op.IsDone(),'Cut failed: '+f['id'])
        shape = op.Shape()
    return shape


def check(shape, expected):
    solids = TopExp_Explorer(shape,TopAbs_SOLID)
    require(solids.More() and BRepCheck_Analyzer(shape).IsValid(),'Invalid solid')
    solids.Next()
    require(not solids.More(),'Expected one solid')
    vol, area = GProp_GProps(), GProp_GProps()
    BRepGProp.VolumeProperties_s(shape,vol)
    BRepGProp.SurfaceProperties_s(shape,area)
    require(abs(vol.Mass()-expected['signed_volume_mm3'])<1e-5,'Volume mismatch')
    require(abs(area.Mass()-expected['surface_area_mm2'])<1e-5,'Area mismatch')
    require(math.dist(vol.CentreOfMass().Coord(),expected['volume_centroid_mm'])<1e-6,'Centroid mismatch')
    return vol.Mass(),area.Mass()


def rebuild(source, output):
    require(output.suffix.lower() in ('.step','.stp'), 'Specify a STEP output')
    data = json.loads(source.read_text(encoding='utf-8-sig'))
    require(output.name.casefold()!=data['source']['filename'].casefold(),'Use a distinct output name')
    shape = build(data)
    check(shape,data['overall'])
    with tempfile.TemporaryDirectory(prefix='cdcy-rebuild-') as tmp:
        path = Path(tmp)/'part.step'
        writer = STEPControl_Writer()
        require(writer.Transfer(shape,STEPControl_AsIs)==IFSelect_RetDone,'STEP transfer failed')
        require(writer.Write(str(path))==IFSelect_RetDone,'STEP export failed')
        reader = STEPControl_Reader()
        require(reader.ReadFile(str(path))==IFSelect_RetDone and reader.TransferRoots()==1,'STEP import failed')
        volume,area = check(reader.OneShape(),data['overall'])
        output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,output)
        print(f'{output}: volume {volume:.9f} mm3, area {area:.9f} mm2')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    rebuild(args.source,args.output)
