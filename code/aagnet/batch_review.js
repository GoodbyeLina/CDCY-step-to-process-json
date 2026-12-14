/*
 * 批量 STEP 零件离线三维复核页控制脚本（配合 feature_review.js 使用）
 *
 * 模块职责：
 *   1. 读取页面内嵌的零件目录 `#catalog` 与逐件数据包 `#partN`，提供搜索、状态筛选与上下件切换；
 *   2. 切换零件或切换“正式结果 / AAGNet 试验对照”时，释放旧面板的观察器与画布内存，
 *      始终只保留当前一件零件的解码网格与双视窗，避免大批量零件页面内存暴涨；
 *   3. 汇总当前零件的包围盒、特征统计、未映射 Situs 面与未入组候选明细，并挂载复核面板。
 *
 * 输入：页面 DOM 节点（#catalog、#partN、#template、#find、#filter、#part、#stage、#mount 等）
 *       以及 feature_review.js 暴露的全局工具（labels、palette、color、node、panel）。
 * 输出：动态更新零件摘要区、未映射说明折叠区以及挂载在 #mount 中的交互式三维复核面板。
 */
// 切换零件时仅保留一对画布与一份已解码网格，防止批量页面占用过多内存。
Object.assign(labels,{no_candidate:'无候选或未映射',stock_face:'毛坯面'});
Object.assign(palette,{no_candidate:color('neutral'),stock_face:color('neutral')});
const byId=id=>document.getElementById(id);
const catalog=JSON.parse(byId('catalog').textContent);
const part=byId('part'), stage=byId('stage'), filter=byId('filter'), find=byId('find');
const mount=byId('mount'), summary=byId('summary'), extra=byId('extra');
let release, modelIndex=-1, model;

// 初始化零件筛选下拉框（统计各筛选条件下的零件数量）
for(const [key,text] of [['all','全部零件'],['pending','有待复核组'],['bore','有孔结构'],['bevel','有倒角'],['trial','AAGNet 对照'],['unmapped','有未映射候选']]) {
  const count=catalog.filter(m=>key==='all'||m[key]).length;
  filter.add(new Option(text+' · '+count+' 件',key));
}

/**
 * 根据零件名关键字与筛选条件重建零件下拉列表，并联动切换复核来源后刷新当前零件视图。
 */
function populate() {
  const q=find.value.trim().toLowerCase();
  part.replaceChildren();
  for(const [i,m] of catalog.entries()) {
    if(!m.name.toLowerCase().includes(q) || (filter.value!=='all'&&!m[filter.value])) continue;
    const title=(i+1)+'　'+m.name+'　·　待复核 '+m.pending+(m.trial?'　◆':'');
    part.add(new Option(title,String(i),false,i===modelIndex));
  }
  byId('back').disabled=byId('forward').disabled=part.length<2;
  part.disabled=!part.length;
  if(filter.value==='trial') stage.value='trial';
  if(['bevel','bore'].includes(filter.value)) stage.value='formal';
  showPart();
}

/**
 * 加载并渲染当前选中的零件：
 *   - 先释放上一个面板的 ResizeObserver/IntersectionObserver 与 Canvas 显存；
 *   - 按需懒解析 `#partN` 的 JSON 网格与特征数据；
 *   - 更新顶部零件摘要、未映射/未入组候选折叠说明，并根据最薄方向自动设定初始观察视角。
 */
function showPart() {
  release?.();
  release=null;
  mount.replaceChildren();
  summary.replaceChildren();
  extra.replaceChildren();
  extra.hidden=true;
  extra.open=false;
  if (!part.value) {
    stage.disabled=true;
    summary.textContent='无匹配零件，请更改零件名或筛选条件。';
    return;
  }
  if(modelIndex!==Number(part.value)) {
    modelIndex=Number(part.value);
    model=JSON.parse(byId('part'+modelIndex).textContent);
  }
  stage.disabled=!model.trial;
  if(stage.disabled) stage.value='formal';
  const trial=stage.value==='trial', data=model[stage.value];
  const dims=model.dimensions.map(x=>+x.toFixed(3));
  // 取包围盒最短边所在轴（薄板厚度方向），用于挑选更易看清主要特征面的默认斜视角
  const narrow=dims.indexOf(Math.min(...dims));
  const count=status=>data.groups.filter(g=>g.status===status).length;
  summary.append(node('b',model.name),node('span','包围盒 '+dims.join(' × ')+' mm'),
    node('span',model.mesh.length+' 个几何面'),node('span',trial?'试验对照':'正式结果'),
    node('span','待复核 '+count('needs_review')+' 组'),node('span','几何通过 '+count('geometry_checks_passed')+' 组','ok'));
  if(count('human_confirmed')) summary.append(node('span','人工确认 '+count('human_confirmed')+' 组','ok'));
  if(trial) summary.append(node('span','原始预测 '+count('raw_neural_prediction')+' 组'));
  else if(!model.checked) summary.append(node('span','未运行单实体几何规则','bad'));
  else summary.append(node('span','其中孔结构 '+catalog[modelIndex].bore+' 组 · 倒角 '+catalog[modelIndex].bevel+' 组'));
  const missing=model.mesh.length-Object.keys(model.face_situs).length;
  const excluded=Object.entries(model.excluded);
  if(missing||excluded.length) {
    extra.hidden=false;
    const btn=node('button',missing?missing+' 面未映射 ↓':'查看未入组候选 ↓');
    btn.onclick=()=>{extra.open=true;extra.scrollIntoView({block:'nearest'})};
    summary.append(btn);
    extra.append(node('summary','Analysis Situs 面号映射与未入组候选'));
    if(missing) extra.append(node('p',missing+' 个几何面缺少可靠的 Situs 对应关系，可在正式结果的「未分组」中查看。以下两套面号不能按顺序配对。'));
    for(const [k,v] of Object.entries(model.unmatched)) extra.append(node('p',k+'候选 · 未映射 Situs 面 '+v.join('、')));
    for(const [k,v] of excluded) extra.append(node('p',k+'候选 · 未纳入该类特征组的几何面 '+v.join('、')));
  }
  mount.append(byId('template').content.cloneNode(true));
  const titles=trial?['AAGNet 原始预测','几何约束修正']:['Analysis Situs 原始候选','正式结果 · 几何判定'];
  mount.querySelectorAll('.pane').forEach((pane,i)=>{
    pane.querySelector('.heading').textContent=titles[i];
    pane.querySelector('canvas').setAttribute('aria-label',titles[i]);
  });
  const input=mount.querySelector('input');
  input.placeholder='跨组查编号、类别或 #几何面号';
  const select=mount.querySelector('.groups');
  select.options[0].text='全部面组 · 按状态着色';
  select.options[1].text='全部面组 · 按特征类型着色';
  const overview=node('button','总览','overview');
  select.before(overview);
  release=panel({...data,mesh:model.mesh,face_situs:model.face_situs,index:0,batch:true,
    angle:[-1.13,-.35,-.38][narrow],tilt:[.31,1.12,.41][narrow]});
  if(!trial && ['bevel','bore'].includes(filter.value)) mount.querySelector('[data-tab='+filter.value+']')?.click();
}
/**
 * 在当前筛选后的零件列表中循环切换到上一件或下一件。
 * @param {number} delta 步进偏移量（-1 上一件，+1 下一件）。
 */
function movePart(delta) {
  part.selectedIndex=(part.selectedIndex+part.length+delta)%part.length;
  showPart();
}
// 绑定顶部导航与筛选控件事件，并在首屏自动填充零件列表
byId('back').onclick=()=>movePart(-1);
byId('forward').onclick=()=>movePart(1);
stage.onchange=part.onchange=showPart;
filter.onchange=find.oninput=populate;
populate();
