"""基于纯几何规则对冻结的 AAGNet 原始预测执行约束与复核编排的主入口模块。

职责：
- 将 AAGNet 原始预测（无人工复核标签输入）映射到 OCCT/STEP 几何面 ID；
- 利用实体内外探针区分圆柱面的“内壁（孔壁）”与“外壁（凸台/外圆柱）”，拦截把外圆柱误判为孔的错误；
- 按优先级依次调度扩展孔系（bores）、复合孔（compound）、棱柱型腔/通槽（prismatic）、
  倒圆/倒角（edge_finishing）、等厚板外轮廓（outer_profile）以及简单通孔/平底盲孔校验器；
- 对未通过严格几何验证或存在未解释冲突的预测面统一标记为 needs_review，绝不静默丢弃或编造特征。

输入：
- geometry (dict): STEP 提取的几何与拓扑结构字典。
- shape (TopoDS_Shape): OCCT 零件实体。
- raw (dict): 冻结的 AAGNet 原始预测 JSON 字典。
- 各类规则开关（compound_holes / edge_finishing / extended_features / outer_profiles）。

输出：
- dict: 符合 `cdcy.aagnet-constrained.v1` schema 的几何约束结果字典（含修正后的逐面预测、特征列表、动作记录与规则统计）。
"""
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
    """判断两个几何面记录是否位于同一个无限圆柱面上（同轴且等半径）。

    参数：
        a (dict): 第一个几何面记录。
        b (dict): 第二个几何面记录。
    返回值：
        bool: 两者均为圆柱面，且半径、规范化轴基准点、规范化轴向在容差内一致时返回 True。
    前置假设：
        a、b 包含 surface_type 与 geometry 字段。
    """
    if a['surface_type']!='Cylinder' or b['surface_type']!='Cylinder':
        return False
    ga,gb = a['geometry'],b['geometry']
    pa,da = canonical_axis(ga['axis_point_mm'],ga['axis_direction'])
    pb,db = canonical_axis(gb['axis_point_mm'],gb['axis_direction'])
    return close(ga['radius_mm'],gb['radius_mm']) and norm(sub(pa,pb))<1e-5 and norm(sub(da,db))<1e-8


def cylindrical_side(face,record,shape,classifier=None):
    """通过在裁剪圆柱面内外径向两侧执行实体点分类探针，交叉验证该圆柱面是内孔壁还是外圆柱壁。

    为什么要这样做（OCCT 易踩坑点）：
    - 单纯信任面的拓扑朝向（TopAbs_FORWARD / TopAbs_REVERSED）在非正规或修复后的 STEP 中可能不可靠；
    - 直接在曲面参数域 [u0, u1]×[v0, v1] 采样可能落到被裁剪掉的孔洞/缺口区域，因此必须先用
      BRepClass_FaceClassifier 过滤出严格位于裁剪面内部（TopAbs_IN）的采样点；
    - 对每个有效点沿径向朝外 (+epsilon) 与朝内 (-epsilon) 各偏移微小距离并用 BRepClass3d_SolidClassifier
      探测实体内外状态：若外侧为实体、内侧为空腔则为 'inner'（孔壁），反之则为 'outer'（外圆柱）；
    - 最终只有当探针投票与面的拓扑朝向（REVERSED->inner, FORWARD->outer）完全一致且无任何歧义票时才给出确定判定。

    参数：
        face (TopoDS_Face): 待探测的 OCCT 圆柱面。
        record (dict): 该面对应的几何记录字典。
        shape (TopoDS_Shape): 所属的单一有效 OCCT 实体。
        classifier (BRepClass3d_SolidClassifier | None): 可复用的实体点分类器实例，为 None 时内部创建。
    返回值：
        dict: 包含 classification ('inner' | 'outer' | 'unknown')、sample_counts、valid_trimmed_samples 与 probe_offset_mm。
    前置假设：
        face 属于单一有效且具有正体积的封闭实体 shape。
    """
    surface = BRepAdaptor_Surface(face,True)
    u0,u1,v0,v1 = surface.FirstUParameter(),surface.LastUParameter(),surface.FirstVParameter(),surface.LastVParameter()
    result = {'classification':'unknown','sample_counts':{},'valid_trimmed_samples':0}
    # 排除无界或数值溢出的异常参数域，避免采样点坐标失真
    if not all(math.isfinite(x) and abs(x)<1e50 for x in (u0,u1,v0,v1)):
        return result
    g = record['geometry']; radius = g['radius_mm']
    p,d = canonical_axis(g['axis_point_mm'],g['axis_direction'])
    # 探针偏移量必须显著大于内核几何容差（100 倍），同时远小于圆柱半径（<= 1%），防止探针穿出薄壁或落在容差壳层内
    epsilon = max(1e-5,100*record.get('kernel_tolerance_mm',1e-7),min(1e-3,radius*1e-4))
    if epsilon>radius*0.01:
        return result
    if classifier is None:
        classifier = BRepClass3d_SolidClassifier(shape)
    votes = Counter()
    for fu in (.1,.3,.5,.7,.9):
        for fv in (.1,.3,.5,.7,.9):
            q = surface.Value(u0+(u1-u0)*fu,v0+(v1-v0)*fv)
            # 先确认采样点落在当前裁剪面的有效区域内，剔除位于裁剪边界外或边上的点
            if BRepClass_FaceClassifier(face,q,1e-7).State()!=TopAbs_IN:
                continue
            result['valid_trimmed_samples'] += 1
            point = xyz(q); t = dot(sub(point,p),d)
            # 计算从圆柱轴线指向采样点的径向向量（外径方向）
            radial = sub(point,[p[j]+t*d[j] for j in range(3)])
            length = norm(radial)
            if length<1e-8:
                continue
            delta = [epsilon*x/length for x in radial]
            classifier.Perform(gp_Pnt(*[point[j]+delta[j] for j in range(3)]),1e-7)
            plus = classifier.State()
            classifier.Perform(gp_Pnt(*[point[j]-delta[j] for j in range(3)]),1e-7)
            minus = classifier.State()
            # 外径侧为实体且轴心侧为空腔 -> 内壁（孔）；外径侧为空腔且轴心侧为实体 -> 外壁（轴/凸台）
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
    """检测某圆柱孔壁是否通过垂直共享平面连接到另一同轴异径内圆柱，用于标记复合阶梯孔上下文。

    注意：本函数只记录台阶上下文证据，不直接给复合特征命名；用于阻止简单单孔校验器误把阶梯孔的局部一段当作独立单孔放行。

    参数：
        ids (list[int]): 待检查的同轴等径圆柱面 ID 列表。
        records (dict[int, dict]): 几何面记录字典。
    返回值：
        list[dict]: 匹配到的台阶上下文列表，每项包含 shared_plane_face_id 与 other_cylinder_face_id。
    前置假设：
        ids 非空且均为同一圆柱上的面。
    """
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
    """基于源几何与 AAGNet 原始预测执行分层几何规则约束（绝不读取人工复核标签或下游生产特征）。

    规则调度与消费优先级：
    1. 扩展孔系（多级孔、锪孔/沉头锥孔、相交孔网）；
    2. 复合孔（两级沉孔、开口沉孔、钻尖盲孔）；
    3. 棱柱型腔/台阶/矩形通槽；
    4. 解析边部倒圆/倒角；
    5. 等厚板件完整外轮廓（先保留外轮廓壁，防止凹圆弧外轮廓被误判为内孔）；
    6. 剩余内圆柱壁的简单通孔/平底盲孔严格校验；
    7. 否决误标为孔的外圆柱面，并将所有未验证或未消费的候选保留为 needs_review。

    参数：
        geometry (dict): STEP 提取的几何与拓扑结构字典。
        shape (TopoDS_Shape): OCCT 零件实体。
        raw (dict): 冻结的 AAGNet 原始预测结果字典。
        compound_holes (bool): 是否启用复合孔发现规则。
        edge_finishing (bool): 是否启用倒圆/倒角发现规则。
        extended_features (bool): 是否启用扩展孔系与棱柱型腔发现规则（自动隐含启用 compound_holes 与 edge_finishing）。
        outer_profiles (bool): 是否启用等厚板外轮廓发现规则（自动隐含启用 extended_features）。
    返回值：
        dict: 符合 `cdcy.aagnet-constrained.v1` 结构的完整约束输出。
    前置假设：
        raw['faces'] 与 shape 的面集合可通过 unique_mapping 建立唯一双射；
        若最终特征归属发生任何面重叠或部分消费，抛出 ValueError 防止静默错误。
    """
    # 高阶规则开关向下兼容并隐式开启依赖的基础规则层级
    extended_features = extended_features or outer_profiles
    compound_holes = compound_holes or extended_features
    edge_finishing = edge_finishing or extended_features
    face_map = mapped(shape,TopAbs_FACE)
    # 通过几何不变量签名将 AAGNet 面索引双向唯一映射到 OCCT 几何面 ID，绝不依赖遍历顺序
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
    # 只有单一、拓扑有效且有符号体积为正的实体，才能安全执行实体内外探针与布尔空腔校验
    valid_solid = (geometry['shape_valid'] and mapped(shape,TopAbs_SOLID).Extent()==1 and
                   geometry['overall']['signed_volume_mm3']>0)
    sides = {}
    for i,f in records.items():
        if f['surface_type']=='Cylinder':
            sides[i] = cylindrical_side(TopoDS.Face_s(face_map.FindKey(i)),f,shape) if valid_solid else {'classification':'unknown','reason':'invalid_or_non_single_solid'}
    hole_seeds = {i for i,f in predicted.items() if f['predicted_class'] in HOLE_CLASSES}
    # 即使逐面语义投票与实例提案不一致，也将提案级别声称为孔的面纳入 claimed 集合，确保不漏检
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

    # 将所有已确认为内壁的圆柱面按“同轴等径且拓扑连通”聚合成候选圆柱壁组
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
            # 外轮廓上的凹圆弧在局部圆柱探针下也可能呈现“内壁”特性；
            # 先将已验证的外轮廓外壁加入 consumed，既保护外轮廓不被误拆成孔，又保留内环通孔继续参与下方孔校验。
            consumed.update(profile['face_ids'])
    for group in cylinder_groups:
        if set(group)&consumed:
            # 同一个同轴连通圆柱壁组不允许被前置复合规则只吃掉一部分
            if not set(group).issubset(consumed):
                raise ValueError('Compound discovery only partly consumed a cylindrical wall group')
            continue
        # 若已验证为等厚板件，则外轮廓之外剩余的内圆柱壁即使被神经网络全预测成毛坯（stock），也应主动参与闭合通孔校验
        if not profile and not set(group)&claimed:
            continue
        measured = cylindrical_feature(group,geometry,shape,True)
        context = compound_context(group,records)
        checked = measured['status']=='validated_simple_geometry' and not context
        issues = list(measured['issues'])
        owned = list(group)
        if checked and measured['type']=='flat_bottom_blind_hole':
            radius = records[group[0]]['geometry']['radius_mm']
            # 平底盲孔的底面必须是完整圆盘且只与当前孔壁邻接，防止把共享的型腔大底面错误吞并进来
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
    # 明确否决“材料在外径内侧（外壁）”却被神经网络标为孔的圆柱面，标记为 external_cylinder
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
        # 保留缺乏内圆柱壁证据的孔类声明为待复核项，不静默丢弃也不强行编造孔特征
        if predicted[i]['predicted_class'] in HOLE_CLASSES or any(p['class'] in HOLE_CLASSES and i in p['ids'] for p in proposals):
            predicted[i]['predicted_class'] = 'unresolved_hole_candidate'
            predicted[i]['decision_source'] = 'insufficient_geometric_hole_evidence'
            predicted[i]['decision_score'] = None
            add([i],'unresolved_hole_candidate','needs_review',['no_verified_inner_cylindrical_wall'])
    # 将尚未被几何规则消费的非孔原始提案按拓扑连通分量保留为待复核特征
    for p in proposals:
        remainder = p['ids']-consumed
        for group in components(remainder,neighbors):
            add(group,p['class'],'needs_review',['non_hole_feature_not_validated_by_these_constraints'])
    # 记录被几何校验拆分到多个输出特征中的原始提案，便于前端复核溯源
    for p in proposals:
        affected = [f for f in features if set(f['geometry_face_ids']) & p['ids']]
        if len(affected)>1:
            actions.append({'action':'split_proposal_by_geometry','source_proposal_id':p['id'],
                            'result_ids':[f['id'] for f in affected]})
    # 最终不变量断言：每个被分配到特征中的几何面只能归属唯一一个特征，禁止重叠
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
