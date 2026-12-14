"""生产级孔系与倒角几何规则编排模块。

职责：
    在基础特征关联与源文件绑定的人工复核完成后运行，对单一有效实体执行孔系
    （简单孔、交叉孔、台阶/沉头/锥底复合孔、平底盲孔）与有界倒角（平面/圆锥倒角）
    的几何规则发现，并按严格优先级合并回 `data['manufacturing']['features']`。

输入：
    - data：由 `extract_step.py` 构建的几何与特征字典（需已包含 `manufacturing` 节点）。
    - shape：对应的 OCCT `TopoDS_Shape` 实体。

输出：
    - 原地更新 `data['manufacturing']`，包括合并后的 `features`、重算的 PMI 关联、
      `candidate_faces_not_grouped`、`unlinked_pmi_labels`、`summary` 与 `geometry_rules`。
"""
from collections import Counter
import math

from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopoDS import TopoDS
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from aagnet.edge_finishing import discover
from aagnet import bores, compound
from aagnet.refine import cylindrical_side, same_cylinder, compound_context
from extract_step import mapped
from step_features import components, cylindrical_feature, close, relink_pmi, sub


def valid_solid(data, shape):
    """判断输入模型是否为单一有效实体（单 Solid 且带符号体积 > 0，排除开放曲面与翻转壳体）。"""
    return (data['shape_valid'] and mapped(shape,TopAbs_SOLID).Extent()==1
            and data['overall']['signed_volume_mm3']>0)


def inspect_bores(data, shape):
    """按固定精炼顺序发现所有孔类特征，不伪造交叉网络或未验证标签。

    参数：
        data: 几何提取结果字典。
        shape: OCCT 实体。
    返回：
        按最小面号排序的孔特征字典列表；若非单一有效实体则返回 None。
    """
    if not valid_solid(data, shape):
        return None
    records = {f['id']:f for f in data['faces']}
    neighbors = {i:set(f['adjacent_face_ids']) for i,f in records.items()}
    fm = mapped(shape,TopAbs_FACE)
    # 复用同一个实体分类器对圆柱面两侧做内外探针分类，比单纯看 Face Orientation 更稳健
    classifier = BRepClass3d_SolidClassifier(shape)
    inner = {i for i,f in records.items() if f['surface_type']=='Cylinder'
             and cylindrical_side(TopoDS.Face_s(fm.FindKey(i)),f,shape,classifier)['classification']=='inner'}
    # 先将邻接且同轴等径的内圆柱面聚合成完整柱段，避免后续规则被接缝或拆分面割裂
    groups = components(inner,neighbors,lambda a,b:same_cylinder(records[a],records[b]))
    found,_ = bores.discover(data,shape,groups)
    used = {i for f in found for i in f['face_ids']}
    # 未被基础孔规则消耗的柱段再送入复合孔（多级台阶、沉头、钻尖盲孔等）识别
    additional,_ = compound.discover(data,shape,[g for g in groups if used.isdisjoint(g)])
    found.extend(additional)
    used.update(i for f in additional for i in f['face_ids'])
    # 对剩余且不处于复合孔上下文中的独立柱段，补检严格的平底盲孔（底面面积与邻接关系需完全闭合）
    for g in groups:
        if not used.isdisjoint(g) or compound_context(g,records):
            continue
        f = cylindrical_feature(g,data,shape,True)
        if f['type']!='flat_bottom_blind_hole' or f['status']!='validated_simple_geometry':
            continue
        caps = f['support_face_ids']
        area = math.pi*records[g[0]]['geometry']['radius_mm']**2
        if len(caps)!=1 or not close(records[caps[0]]['area_mm2'],area) or neighbors[caps[0]]!=set(g):
            continue
        found.append(dict(type=f['type'],face_ids=sorted(g+caps),geometry=f['geometry'],
                          component_roles={'cylindrical_walls':g,'flat_bottom':caps}))
    # 防御性断言：任何面都不能同时归属两个孔特征
    counts = Counter(i for f in found for i in f['face_ids'])
    if any(n>1 for n in counts.values()):
        raise ValueError('Overlapping bore groups: '+data['source']['filename'])
    return sorted(found,key=lambda f:min(f['face_ids']))


def inspect_bevels(data, shape):
    """在单一有效实体上识别有界平面倒角与圆锥倒角过渡面。

    参数：
        data: 几何提取结果字典。
        shape: OCCT 实体。
    返回：
        倒角特征字典列表；若非单一有效实体则返回 None。
    """
    if not valid_solid(data,shape):
        return None
    # 仅在平面和圆锥面上检索有界倒角，屏蔽其他曲面类型，且不依赖槽腔候选面范围
    # Recognize bounded bevels on planes and cones, irrespective of cavity proposals.
    excluded = {f['id'] for f in data['faces'] if f['surface_type'] not in ('Plane','Cone')}
    found, _ = discover(data,shape,excluded)
    return found



def apply_rules(data, shape):
    """生产几何规则总入口：对单有效实体执行孔系与倒角发现并合并结果。"""
    m = data['manufacturing']
    if not valid_solid(data, shape):
        m['geometry_rules'] = {'status':'skipped_not_single_valid_solid'}
        return
    combine(data, inspect_bores(data, shape), inspect_bevels(data, shape))


def combine(data, holes, bevels):
    """按优先级将新发现的孔系与倒角特征合并进原特征列表，并保留未受影响特征的既有编号。

    合并优先级：human_confirmed > bore > bevel > remaining_base_features。
    不变量：
        1. 绝不覆盖人工已确认（human_confirmed）的任何面；
        2. 绝不把已验证特征或圆柱段拦腰切开（仅允许从 blend/cavity 候选面组中剥离被消耗的面）；
        3. 合并后不得丢失原特征列表中已覆盖的任何面。
    """
    m = data['manufacturing']
    original = m['features']
    records = {f['id']:f for f in data['faces']}
    neighbors = {i:set(f['adjacent_face_ids']) for i,f in records.items()}
    # 人工确认过的面受到最高级保护，生产规则一律跳过与之重叠的候选项
    protected = {i for f in original if f['status']=='human_confirmed' for i in f['face_ids']}
    consumed = set()
    serial = max((int(f['id'][1:]) for f in original),default=0)

    def allocate():
        """递增分配新的 F0001 格式特征编号，避免与既有特征冲突。"""
        nonlocal serial
        serial += 1
        return f'F{serial:04d}'

    accepted = []
    for family, candidates in [('bore', holes), ('bevel', bevels)]:
        for item in candidates:
            ids = set(item['face_ids'])
            if not ids or ids-records.keys() or len(ids)!=len(item['face_ids']):
                raise ValueError('Invalid rule face set')
            if ids & (protected | consumed):
                continue
            donors = [f for f in original if ids.intersection(f['face_ids'])]
            # 保护已验证特征和圆柱段的拓扑完整性：只有宽泛的圆角/槽腔候选面组允许被部分剥离
            # Never cut a verified feature or a cylinder segment in half.
            if any(set(f['face_ids'])-ids and f['type'] not in
                   ('blend_candidate_group','cavity_candidate_group') for f in donors):
                continue
            consumed.update(ids)
            accepted.append({**item, 'id':allocate(), 'rule_family':family,
                'status':'geometry_checks_passed', 'source_command':'geometry_'+family,
                'support_face_ids':item.get('context_face_ids',[]),
                'issues':[], 'supersedes_feature_ids':[f['id'] for f in donors]})

    features = []
    for f in original:
        ids = set(f['face_ids'])
        if ids.isdisjoint(consumed):
            features.append(f)
            continue
        # 若原候选组仅被部分消耗，剩余面可能不再连通，需重新按邻接关系拆分并重算包围盒
        for group in components(ids-consumed,neighbors):
            boxes = [records[i]['bbox_mm'] for i in group]
            lo = [min(box['min'][j] for box in boxes) for j in range(3)]
            hi = [max(box['max'][j] for box in boxes) for j in range(3)]
            features.append({**f, 'id':allocate(), 'face_ids':group,
                'geometry':{'bbox_mm':{'min':lo,'max':hi,'size':sub(hi,lo)}},
                'supersedes_feature_ids':[f['id']]})
    features.extend(accepted)
    features.sort(key=lambda f:int(f['id'][1:]))
    # 完整性守恒检查：原特征覆盖的所有面必须全部出现在最终特征集合中
    covered = {i for f in features for i in f['face_ids']}
    if {i for f in original for i in f['face_ids']}-covered:
        raise ValueError('Rule application lost a previously grouped face')
    m['features'] = features
    # 特征编号与组成面发生变化后，必须全量重算 PMI 双向关联与汇总计数
    relink_pmi(data,features)
    m['candidate_faces_not_grouped'] = {k:sorted(set(v)-covered) for k,v in m['candidate_face_ids'].items()}
    m['unlinked_pmi_labels'] = [x['label'] for k in ('dimensions','geometric_tolerances','datums')
                                for x in data['pmi'][k] if not x['feature_links']]
    counts = Counter(f['status'] for f in features)
    m['summary'] = dict(feature_records=len(features),
        validated_simple_features=counts['validated_simple_geometry'],
        validated_rule_features=counts['geometry_checks_passed'],
        geometry_checks_passed=counts['validated_simple_geometry']+counts['geometry_checks_passed'],
        human_confirmed=counts['human_confirmed'], needs_review=counts['needs_review'])
    m['geometry_rules'] = {'status':'completed',
        'accepted_counts':dict(Counter(f['type'] for f in accepted)),
        'priority':['human_confirmed','bore','bevel','remaining_base_features']}
    m['limitations'] = [
        'Partial coverage. Unresolved proposals may overlap each other.',
        'Bore and bevel dimensions are geometric. A conical mouth does not establish fastener or deburring intent.',
        'PMI links preserve target overlap. No machining history or missing tolerances inferred.']
