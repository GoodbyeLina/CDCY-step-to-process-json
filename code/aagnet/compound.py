"""基于纯几何拓扑与布尔空腔校验的复合孔（沉孔、开口沉孔、钻尖盲孔）发现模块。

职责：
- 在不依赖文件名、人工复核标签或预设尺寸的前提下，从已分组的内圆柱壁中识别：
  1. 同轴阶梯沉孔（counterbore / open_counterbore）；
  2. 圆柱壁 + 完整圆锥底的钻尖盲孔（drill_point_blind_hole）。
- 对每个候选复合孔执行严格的几何校验器（reviewed_hole / reviewed_open_counterbore）与 OCCT 布尔交集空腔体积校验。

输入：
- geometry (dict): STEP 提取的几何与拓扑结构字典。
- shape (TopoDS_Shape): OCCT 单一有效实体。
- cylinder_groups (list[list[int]]): 已通过内壁判定的同轴等径连通圆柱面组列表。

输出：
- accepted (list[dict]): 无归属冲突且通过全部几何与空腔校验的复合孔候选列表。
- summary (dict): 接受统计、拒绝原因计数与存在重叠归属的歧义面 ID 列表。
"""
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
    """汇总同一圆柱面组的规范轴线、半径及 360° 周向完整性。

    参数：
        ids (list[int]): 同轴等径连通的圆柱面 ID 列表。
        records (dict[int, dict]): 几何面记录字典（按面 ID 索引）。
    返回值：
        dict: 包含 ids、axis_point、axis_direction、radius 和 complete（布尔值，表示总侧面积是否等于完整圆柱 2*pi*r*L）的描述字典。
    前置假设：
        ids 非空，且其中所有面共享同一圆柱几何（同轴且等半径）。
    """
    first=records[ids[0]]['geometry']
    p,d=canonical_axis(first['axis_point_mm'],first['axis_direction'])
    ts=[dot(point,d) for i in ids for point in records[i]['geometry']['axial_endpoints_mm']]
    length=max(ts)-min(ts); radius=first['radius_mm']
    area=sum(records[i]['area_mm2'] for i in ids)
    # 通过累加所有面片的面积与理论整圆侧面积 2*pi*r*L 比对，判断是否构成完整 360° 闭合圆柱壁
    return {'ids':ids,'axis_point':p,'axis_direction':d,'radius':radius,
            'complete':length>1e-5 and close(area,2*math.pi*radius*length,max(1e-5,2*math.pi*radius*length*1e-7))}


def coaxial(a,b):
    """判断两个圆柱（或圆锥）描述字典是否共轴。

    参数：
        a (dict): 含 axis_point 与 axis_direction 的几何描述字典。
        b (dict): 含 axis_point 与 axis_direction 的几何描述字典。
    返回值：
        bool: 规范化轴线基准点距离 < 1e-5 mm 且方向差 < 1e-8 时返回 True。
    前置假设：
        a、b 的 axis_point 与 axis_direction 已经过 canonical_axis 规范化（消除了方向正负号与轴上原点漂移）。
    """
    return norm(sub(a['axis_point'],b['axis_point']))<1e-5 and norm(sub(a['axis_direction'],b['axis_direction']))<1e-8


def assert_void(shape,tool,nominal_volume):
    """通过 OCCT 布尔交集校验名义孔/腔体体积内不存在实体材料阻挡。

    为什么要这样做：
    - 仅检查轴线无阻挡或边界闭合，无法排除孔内存在凸台、筋板、偏心柱或自相交实体侵入的情况；
    - 构造理论空腔实体 tool 与零件 shape 做 BRepAlgoAPI_Common 布尔交，并只累计交集中的实体（TopAbs_SOLID）体积，
      可忽略重合边界产生的零厚度面/边接触，精确验证名义体积内确实完全为空。

    参数：
        shape (TopoDS_Shape): 待校验的零件实体。
        tool (TopoDS_Shape): 构造的名义空腔工具体（圆柱、圆锥或拉伸棱柱）。
        nominal_volume (float): 名义空腔的理论体积（mm^3），用于计算相对容差阈值。
    返回值：
        None: 校验通过时静默返回；布尔失败或交集存在超差实体材料时抛出 ValueError。
    前置假设：
        shape 为有效实体，tool 为封闭有效实体，nominal_volume > 0。
    """
    common=BRepAlgoAPI_Common(shape,tool)
    if not common.IsDone():
        raise ValueError('Could not verify nominal compound-hole void')
    solids=mapped(common.Shape(),TopAbs_SOLID); material=0.0
    for i in range(1,solids.Extent()+1):
        props=GProp_GProps(); BRepGProp.VolumeProperties_s(solids.FindKey(i),props)
        material+=abs(props.Mass())
    # 允许极微小数值误差（max(1e-7, nominal_volume * 1e-8)），避免边界切触导致的浮点噪声误报
    if material>max(1e-7,nominal_volume*1e-8):
        raise ValueError('Material obstructs the nominal compound-hole volume')


def check_clearance(shape,kind,g):
    """按复合孔类型构造完整名义空腔（底孔圆柱 + 沉孔圆柱 / 钻尖圆锥）并执行布尔空腔校验。

    参数：
        shape (TopoDS_Shape): 零件 OCCT 实体。
        kind (str): 复合孔类型（'counterbore'、'open_counterbore' 或 'drill_point_blind_hole'）。
        g (dict): 几何校验器输出的特征尺寸与关键端点字典。
    返回值：
        None: 校验通过则正常返回，否则抛出 ValueError。
    前置假设：
        g 已通过 reviewed_hole 或 reviewed_open_counterbore 验证并包含对应端点坐标与直径。
    """
    def cylinder(a,b,radius):
        delta=sub(b,a); height=norm(delta)
        if height<1e-5:
            raise ValueError('Compound cylinder has no axial length')
        # 使用 gp_Ax2(起点, 轴向向量) 构造沿 a->b 方向的精确名义圆柱工具体
        tool=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*a),gp_Dir(*delta)),radius,height).Shape()
        assert_void(shape,tool,math.pi*radius*radius*height)
    if kind in ('counterbore','open_counterbore'):
        cylinder(g['shoulder_center_mm'],g['pilot_exit_center_mm'],g['pilot_diameter_mm']/2)
        cylinder(g['shoulder_center_mm'],g['counterbore_entry_center_mm'],g['counterbore_diameter_mm']/2)
    else:
        radius=g['diameter_mm']/2
        cylinder(g['entry_center_mm'],g['cylinder_bottom_center_mm'],radius)
        delta=sub(g['cylinder_bottom_center_mm'],g['tip_mm']); height=norm(delta)
        # BRepPrimAPI_MakeCone 从钻尖（半径 0）沿轴向张开至圆柱底面（半径 radius）
        tool=BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*g['tip_mm']),gp_Dir(*delta)),0,radius,height).Shape()
        assert_void(shape,tool,math.pi*radius*radius*height/3)


def discover(geometry,shape,cylinder_groups):
    """从几何模型与已分组的内圆柱壁中搜索并校验复合孔特征。

    注意：搜索过程绝不引入文件名、人工复核标签、预设半径或期望类别。

    参数：
        geometry (dict): 提取的 STEP 几何与拓扑字典。
        shape (TopoDS_Shape): 单一有效的零件 OCCT 实体。
        cylinder_groups (list[list[int]]): 尚未被其他特征占用的内圆柱面组列表。
    返回值：
        tuple[list[dict], dict]:
            - accepted: 通过校验且无面归属冲突的复合孔特征列表；
            - summary: 统计信息（accepted_counts、rejected_reason_counts、ambiguous_owned_face_ids、reference_labels_used）。
    前置假设：
        cylinder_groups 中的每个面组均已通过内侧材料探针验证为孔壁（内圆柱面）。
    """
    records={f['id']:f for f in geometry['faces']}
    groups=[describe_group(ids,records) for ids in cylinder_groups]
    owner={i:k for k,g in enumerate(groups) for i in g['ids']}
    candidates=[]; rejected=Counter(); stepped_groups=set()
    # 第一阶段：以垂直于孔轴的平面作为台阶肩面，配对同轴异径的相邻圆柱组（沉孔 / 开口沉孔）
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
            # 导孔（小径段）必须是完整 360° 圆柱；大径段若缺口则按开口沉孔（open_counterbore）处理
            if not small['complete']:
                rejected['incomplete_pilot_wall']+=1; continue
            kind='counterbore' if large['complete'] else 'open_counterbore'
            walls=sorted(small['ids']+large['ids'])
            try:
                if kind=='counterbore':
                    ids=sorted(walls+[plane['id']]); context=[]
                    g,roles=reviewed_hole(geometry,shape,ids,kind)
                else:
                    # 开口沉孔的肩面往往与外部阶梯/基准面共用，因此肩面仅作为 context_face_ids，不独占归属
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
    # 第二阶段：将邻接圆锥面聚合为连通分量，与完整单级圆柱壁配对识别钻尖盲孔
    cones={i for i,f in records.items() if f['surface_type']=='Cone'}
    cone_groups=components(cones,{i:set(records[i]['adjacent_face_ids']) for i in cones})
    for k,group in enumerate(groups):
        if not group['complete']:
            continue
        nearby={j for i in group['ids'] for j in records[i]['adjacent_face_ids']}
        for cone_ids in cone_groups:
            if not nearby & set(cone_ids):
                continue
            # 已经涉及直径台阶的圆柱段交由扩展孔系（bores.py）或人工复核处理，避免在此拆碎多级孔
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
    # 多级阶梯孔可能同时触发多个合法的局部两级子模式。
    # 严禁贪心挑选其中一个当作完整特征上报；凡是发生面归属重叠的候选全部弃权，留给复核。
    unique={ (c['type'],tuple(c['face_ids']),tuple(c['context_face_ids'])):c for c in candidates }
    candidates=sorted(unique.values(),key=lambda c:(min(c['face_ids']),c['type']))
    counts=Counter(i for c in candidates for i in c['face_ids'])
    ambiguous={i for i,count in counts.items() if count>1}
    accepted=[c for c in candidates if not set(c['face_ids']) & ambiguous]
    rejected['overlapping_compound_hypotheses']=len(candidates)-len(accepted)
    return accepted,{'accepted_counts':dict(Counter(c['type'] for c in accepted)),
                     'rejected_reason_counts':dict(rejected),'ambiguous_owned_face_ids':sorted(ambiguous),
                     'reference_labels_used':False}
