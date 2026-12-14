/*
 * 离线三维特征复核核心渲染与交互引擎（零外部依赖，纯 Canvas 2D 软光栅化）
 *
 * 模块职责：
 *   1. 读取页面内嵌的三维网格与特征分组数据（`#viewer-data`、`#review-labels`），支持单页多零件
 *      （evaluate.py 报告）与按需挂载单零件（batch_review.js 批量复核页）两种运行模式；
 *   2. 使用正交投影 + 逐像素深度缓冲（Z-buffer）同步渲染左右双视窗，提供遮挡透视高亮、
 *      面边界描边与细小特征的文字引线标注；
 *   3. 维护右侧特征分组标签页、搜索过滤、键盘/按钮步进、定位放大、仅看选中与点选拾取交互。
 *
 * 输入：DOM 中的 `#viewer-data`、`#review-labels`、`.review` 面板结构及 CSS 自定义配色变量。
 * 输出：在 Canvas 上绘制交互式三维零件视图，并在信息栏展示当前面组与点选面的双编号（Situs / 几何面号）。
 */
// 离线运行，每个模型对应独立复核面板；所有面号统一使用几何面命名空间。
'use strict';
const records = JSON.parse(document.querySelector('#viewer-data').textContent);
const labels = JSON.parse(document.querySelector('#review-labels').textContent);
// 从 feature_review.css 的 :root 读取统一状态色，保证画布着色与图例、徽标严格一致
const style = getComputedStyle(document.documentElement);
const color = key => style.getPropertyValue('--' + key).trim();
const statusColors = {
  raw_neural_prediction:color('raw'), geometry_checks_passed:color('pass'),
  needs_review:color('pending'), hole_label_rejected:color('rejected'),
  not_grouped:color('neutral'), reference:'#9060cd', human_confirmed:'#087969', candidate:color('raw')
};
Object.assign(labels, {
  raw_neural_prediction:'原始预测', geometry_checks_passed:'几何通过', needs_review:'待复核',
  hole_label_rejected:'否决孔标签', not_grouped:'未分组', reference:'参考',
  human_confirmed:'人工确认', candidate:'原始候选'
});
const stages = {current:'当前', raw:'原始', previous:'上轮', reference:'参考'};
// 选中未分组面时使用的醒目亮紫色（与常规状态色区分）
const pickedFace='#8526ed';
const palette = {...statusColors, through_hole:'#387fe1', stock:'#aabbd0', outer_profile:color('pass'),
  triangular_through_slot:'#9060cd', circular_through_slot:'#099d9f', external_cylinder:color('rejected')};

/**
 * 根据状态或类别键返回十六进制颜色；未预设的类别按固定色板循环分配并缓存。
 * @param {string} key 状态码或特征类别名。
 * @returns {string} `#rrggbb` 颜色字符串。
 */
function paint(key) {
  if (!palette[key]) {
    const cycle=['#5872c1','#8e63b7','#429d78','#b59135','#6b9e45','#c27b43','#6e74a7','#ac8a59','#1a9f9a','#ba5590','#75a24c','#cf7152','#6f8f72'];
    palette[key]=cycle[Object.keys(palette).length%cycle.length];
  }
  return palette[key];
}

/** 创建带文本内容与可选 class 的 DOM 元素。 */
function node(tag, text, cls) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}

/** 创建图例或列表项前的方形色块标记。 */
function mark(tint) {
  const el = node('i','','mark');
  el.style.background = tint;
  return el;
}

/**
 * 计算面集合的轴对齐包围盒中心与最大边长，用于视图居中与“定位放大”缩放比例计算。
 * @param {Array<{vertices: number[][]}>} mesh 网格面数组。
 * @returns {{center: number[], extent: number}} 包围盒中心坐标与最大跨度（下限 1e-6 防除零）。
 */
function bounds(mesh) {
  const lo = [Infinity,Infinity,Infinity], hi = lo.map(x => -x);
  for (const f of mesh) for (const p of f.vertices) {
    for (let i=0;i<3;i++) {
      lo[i] = Math.min(lo[i],p[i]);
      hi[i] = Math.max(hi[i],p[i]);
    }
  }
  return {center:lo.map((v,i)=>(v+hi[i])/2), extent:Math.max(1e-6,...hi.map((v,i)=>v-lo[i]))};
}

/**
 * 将已投影的三角形列表通过逐像素深度缓冲（Z-buffer）光栅化到单个 Canvas 视窗。
 * 说明：分别维护最近可见面缓冲（front）与选中面缓冲（highlight），原因有二：
 *   1. 若仅按三角形质心深度排序，带孔大平面与孔壁会产生穿插条纹；
 *   2. 分离记录选中面后，可在后处理阶段对被实体遮挡的选中面叠加半透明透视高亮（ghost）。
 *
 * @param {object} pane 视窗状态对象（含 canvas、ids、tags、tint、byFace、callout）。
 * @param {Array} triangles 当前视角下已投影并计算明暗的三角形列表。
 * @param {number} w 画布物理像素宽。
 * @param {number} h 画布物理像素高。
 * @param {object|null} active 当前选中的特征组（null 表示总览模式）。
 * @param {boolean} solo 是否开启“仅看选中”隔离显示。
 */
function render(pane, triangles, w, h, active, solo) {
  const {canvas, ids} = pane;
  if (canvas.width!==w || canvas.height!==h) {canvas.width=w; canvas.height=h}
  const context=canvas.getContext('2d');
  const image=context.createImageData(w,h), pixels=image.data;
  const depth=new Float32Array(w*h).fill(-Infinity);
  const front=new Uint32Array(w*h), highlight=new Uint32Array(w*h);
  const rgb=new Map();
  function components(tint) {
    if (!rgb.has(tint)) {
      const value=parseInt(tint.slice(1),16);
      rgb.set(tint,[value>>16,(value>>8)&255,value&255]);
    }
    return rgb.get(tint);
  }
  let anchor=null, largest=-1;
  for (const {id,a,b,p,shade} of triangles) {
    const selected=ids.has(id);
    if (solo&&!selected) continue;
    const tint=active && !selected ? '#c4d1e1' : active && !pane.byFace ? pane.tint : paint(pane.tags[id]);
    const light=selected ? .94+.06*shade : .73+.27*shade;
    const [red,green,blue]=components(tint).map(c=>Math.round(c*light));
    const x1=b[0]-a[0], y1=b[1]-a[1], x2=p[0]-a[0], y2=p[1]-a[1];
    const det=x1*y2-x2*y1, du=y2/det, dv=-y1/det;
    if (selected && pane.callout && Math.abs(det)>largest) {
      const x=(a[0]+b[0]+p[0])/3, y=(a[1]+b[1]+p[1])/3;
      if(x>=0 && y>=0 && x<w && y<h) {anchor=[x,y];largest=Math.abs(det)}
    }
    const left=Math.max(0,Math.ceil(Math.min(a[0],b[0],p[0])));
    const right=Math.min(w-1,Math.floor(Math.max(a[0],b[0],p[0])));
    const top=Math.max(0,Math.ceil(Math.min(a[1],b[1],p[1])));
    const bottom=Math.min(h-1,Math.floor(Math.max(a[1],b[1],p[1])));
    for (let y=top;y<=bottom;y++) {
      let u=((left-a[0])*y2-(y-a[1])*x2)/det;
      let v=((y-a[1])*x1-(left-a[0])*y1)/det;
      for (let x=left,i=y*w+left;x<=right;x++,i++,u+=du,v+=dv) {
        if(u< -1e-7 || v< -1e-7 || u+v>1.0000001) continue;
        if(selected) highlight[i]=id;
        const z=a[2]+u*(b[2]-a[2])+v*(p[2]-a[2]);
        if(z<=depth[i]) continue;
        depth[i]=z; front[i]=id;
        pixels[i*4]=red; pixels[i*4+1]=green; pixels[i*4+2]=blue; pixels[i*4+3]=255;
      }
    }
  }
  // 后处理：叠加被遮挡选中面的透视高亮（ghost）及相邻不同面 ID 之间的轮廓压暗描边（edge）
  const accent=active ? components(pane.tint) : null;
  for (let i=0;i<front.length;i++) {
    const id=front[i];
    if (!id) continue;
    const ghost=highlight[i]&&!ids.has(id);
    const edge=front[i-1]!==id || front[i-w]!==id ||
      (ghost&&(!highlight[i-1]||!highlight[i-w]));
    if (!ghost&&!edge) continue;
    const glow=ghost&&pane.byFace ? components(paint(pane.tags[highlight[i]])) : accent;
    for (let j=0;j<3;j++) {
      const k=i*4+j;
      if (ghost) pixels[k]=pixels[k]*.4+glow[j]*.6;
      if (edge) pixels[k]*=.74;
    }
  }
  // 缓存当前帧的逐像素面 ID 缓冲，供点击 Canvas 时 O(1) 反查命中的几何面
  pane.front=front;
  context.putImageData(image,0,0);
  // 为倒角、孔结构或未分组面绘制带圆点的编号引线，即使细长面不足 1 像素宽也能清晰定位
  if (anchor) {
    const [x,y]=anchor, ratio=h/canvas.clientHeight;
    const tx=x/ratio, ty=y/ratio, width=w/ratio, height=h/ratio;
    context.save();
    context.scale(ratio,ratio);
    context.font='bold 13px "Segoe UI",sans-serif';
    const bw=context.measureText(pane.callout).width+16;
    const bx=Math.max(2,Math.min(width-bw-2,tx<width/2?tx+25:tx-25-bw));
    const by=ty>height/2?ty-50:ty+26;
    context.beginPath();
    context.moveTo(tx,ty); context.lineTo(bx+bw/2,by+12);
    context.strokeStyle='#fff'; context.lineWidth=4; context.stroke();
    context.strokeStyle=pane.tint; context.lineWidth=2; context.stroke();
    context.fillStyle=pane.tint;
    context.beginPath(); context.arc(tx,ty,4,0,2*Math.PI); context.fill();
    context.strokeStyle='#fff'; context.stroke();
    context.beginPath(); context.roundRect(bx,by,bw,24,5); context.fill(); context.stroke();
    context.fillStyle='#fff'; context.fillText(pane.callout,bx+8,by+17);
    context.restore();
  }
}

/**
 * 初始化单个零件的完整复核面板（视窗渲染、分组列表、搜索筛选、拖拽旋转与点选拾取）。
 *
 * @param {object} d 单件模型数据包（包含 index、mesh、groups、face_situs、face_classes、face_statuses 等）。
 * @returns {Function} 销毁回调：断开观察器、取消动画帧并清空 Canvas 显存（供批量页切件调用）。
 */
function panel(d) {
  const box = document.getElementById('review'+d.index);
  const get = s => box.querySelector(s);
  const select = get('.groups'), search = get('input'), list = get('.list');
  const panes = [...box.querySelectorAll('.pane')].map((pane,i)=>({
    canvas:pane.querySelector('canvas'), legend:pane.querySelector('.legend'),
    original:i===0 && !!pane.nextElementSibling
  }));
  const groups = d.groups;
  const channels = {'':d.face_classes, status:d.face_statuses, previous:d.previous_face_classes};
  const whole = bounds(d.mesh);
  const raw = groups.filter(g=>g.stage==='raw');
  const buckets = new Map();
  const groupTitle = g => stages[g.stage]+' '+g.id+' · '+g.name;
  for (const [i,g] of groups.entries()) {
    g.index = i;
    g.bucket = g.stage==='current' ? g.status : g.stage;
    select.add(new Option(groupTitle(g)+' · '+labels[g.status], String(i)));
    if (!buckets.has(g.bucket)) buckets.set(g.bucket,[]);
    buckets.get(g.bucket).push(g);
    if (g.family) {
      if (!buckets.has(g.family)) buckets.set(g.family,[]);
      buckets.get(g.family).push(g);
    }
  }
  let bucket, visible=[], active=null, solo=false, selected=new Set(), related=new Set();
  let angle, tilt, focus, scale, panX, panY, drag, frame, onscreen=false;
  /** 重置视角为默认斜视角，并将焦点与缩放恢复至整件模型。 */
  function reset() {
    angle=d.angle??-.48; tilt=d.tilt??.42; focus=whole.center; scale=1; panX=panY=0;
  }
  /** 将当前选中面组的包围盒居中并按比例放大至视窗中央。 */
  function locate() {
    const region = d.mesh.filter(f=>selected.has(f.geometry_face_id));
    if (!region.length) return;
    const target = bounds(region);
    focus=target.center; scale=whole.extent/target.extent; panX=panY=0;
    request();
  }
  /** 根据当前标签页（bucket）与搜索词刷新右侧特征列表，并将当前激活行滚动至可视区内。 */
  function updateList() {
    for (const b of get('.tabs').children) b.classList.toggle('active',b.dataset.tab===bucket);
    const q=search.value.trim().toLowerCase();
    visible=(q&&d.batch ? groups : buckets.get(bucket)||[]).filter(g=>
      q.startsWith('#') ? g.faces.includes(Number(q.slice(1))) : groupTitle(g).toLowerCase().includes(q));
    list.replaceChildren();
    for (const g of visible) {
      const row=node('button','','row');
      const tint=g===active && g.status==='not_grouped' ? pickedFace : paint(g.status);
      row.style.setProperty('--accent',tint);
      row.classList.toggle('pending',g.status==='needs_review');
      row.classList.toggle('active',active===g);
      row.append(mark(tint),node('code',g.id),node('span',g.name),node('small',g.faces.length+' 面'));
      row.onclick=()=>choose(g);
      list.append(row);
    }
    if (!visible.length) list.append(node('p','无匹配面组'));
    get('.nav span').textContent=(visible.includes(active) ? visible.indexOf(active)+1+' / '+visible.length : '共 '+visible.length+' 组');
    get('.prev').disabled=get('.next').disabled=!visible.length;
    const row=get('.row.active');
    if (row) {
      const r=row.getBoundingClientRect(), l=list.getBoundingClientRect();
      if (r.top<l.top) list.scrollTop+=r.top-l.top;
      if (r.bottom>l.bottom) list.scrollTop+=r.bottom-l.bottom;
    }
  }
  /**
   * 响应面组或着色模式切换：同步选中面集合、关联原始组、下方详情栏、图例与双视窗着色配置。
   * @param {boolean} [keepView=false] 为 true 时保持当前相机角度与缩放（用于点击模型面拾取）。
   */
  function change(keepView=false) {
    active=groups[select.value]||null;
    selected=new Set(active?.faces||[]);
    const sources=raw.filter(g=>g.faces.some(i=>selected.has(i)));
    related=new Set(sources.flatMap(g=>g.faces));
    const ungrouped=active?.status==='not_grouped';
    if (!related.size || active?.stage==='raw' || ungrouped) related=selected;
    const info=get('.pick');
    info.replaceChildren();
    if (active) {
      if (!active.family || active.family!==bucket) bucket=active.bucket;
      if (!visible.includes(active)) search.value='';
      const ids=active.faces.map(i=>d.face_situs[i]??'—').join('、');
      info.append(node('b',groupTitle(active)+'　'+labels[active.status]),
        node('div','Situs 面 '+ids+'　·　几何面 '+active.faces.join('、')));
      if (active.detail) info.append(node('div',active.detail));
      if (d.batch && active.status!=='not_grouped') {
        const tags=new Set(active.faces.map(i=>d.raw_names[i]));
        info.append(node('div','所选面原始标签　'+[...tags].join(' / ')));
      }
      if (sources.length && active.stage!=='raw') info.append(node('div','关联原始组 '+sources.map(g=>g.id).join('、')));
      if (d.batch) {
        const linked=groups.filter(g=>g!==active && g.stage!=='raw' && g.faces.some(i=>selected.has(i)));
        if (linked.length) {
          const line=node('div','关联面组 ');
          for (const g of linked) {
            const btn=node('button',g.id+' '+g.name+' · '+labels[g.status]);
            btn.onclick=()=>choose(g);
            line.append(btn);
          }
          info.append(line);
        }
      }
      if (active.issues?.length) info.append(node('div',active.issues.join('，')));
    } else info.textContent='从特征列表选择面组，或点击模型查看面号和预测标签。';
    info.append(node('div','','hit'));
    solo=false;
    get('.solo').setAttribute('aria-pressed','false');
    get('.solo').disabled=get('.locate').disabled=!active;
    updateList();
    if (keepView!==true) reset();
    for (const pane of panes) {
      pane.tags=pane.original ? d.raw_face_classes : channels[select.value] || d.face_classes;
      pane.byFace=d.batch && !ungrouped && !active?.family && (pane.original || active?.stage==='raw');
      if (pane.byFace && !pane.original) pane.tags=d.face_statuses;
      pane.ids=pane.original ? related : selected;
      pane.tint=ungrouped ? pickedFace : pane.original ? color('raw') : active && paint(active.status);
      pane.callout=ungrouped || active?.family ? active.id : null;
      pane.legend.replaceChildren();
      function key(name,tint) {
        const el=node('span','');
        el.append(mark(tint),name);
        pane.legend.append(el);
      }
      if (ungrouped) key('选中几何面 '+active.id+' · '+active.name,pickedFace);
      else if (active && pane.byFace) {
        for (const tag of new Set([...pane.ids].map(id=>pane.tags[id]))) key(labels[tag]||tag,paint(tag));
      }
      else if (active) key(pane.original ? (sources.length?'关联原始组':'对应面') : groupTitle(active),pane.tint);
      else for (const tag of new Set(Object.values(pane.tags))) key(labels[tag]||tag,paint(tag));
    }
    request();
  }
  /** 选中指定特征组并同步更新下拉框与视窗。 */
  function choose(g,keepView=false) {
    if (!g) return;
    select.value=String(g.index);
    change(keepView);
  }
  /** 在当前可见特征列表中按方向（-1 / +1）循环切换上一组或下一组。 */
  function step(dir) {
    const at=visible.indexOf(active);
    choose(visible[at<0 ? 0 : (at+dir+visible.length)%visible.length]);
  }
  for (const key of ['needs_review','geometry_checks_passed','human_confirmed','hole_label_rejected','raw_neural_prediction','raw','bore','bevel','not_grouped','previous','reference']) {
    if (!buckets.has(key)) continue;
    const name=({geometry_checks_passed:'通过',hole_label_rejected:'否决',raw_neural_prediction:'预测',bevel:'倒角',bore:'孔结构'})[key]||stages[key]||labels[key];
    const b=node('button',name+' '+buckets.get(key).length);
    b.dataset.tab=key;
    b.onclick=()=>{search.value=''; bucket=key; choose(buckets.get(key)[0])};
    get('.tabs').append(b);
  }
  get('.prev').onclick=()=>step(-1);
  get('.next').onclick=()=>step(1);
  search.oninput=()=>{
    updateList();
    if(visible.length) choose(visible[0]);
    else if(d.batch){select.value='status';change()}
  };
  select.onchange=change;
  get('.locate').onclick=locate;
  get('.solo').onclick=e=>{
    solo=!solo;e.currentTarget.setAttribute('aria-pressed',String(solo));
    if(solo) locate(); else {reset();request()}
  };
  get('.reset').onclick=()=>{reset();request()};
  get('.front').onclick=()=>{reset();angle=tilt=0;request()};
  box.onkeydown=e=>{
    if (e.target.matches('select,input')) return;
    if (['ArrowLeft','ArrowRight'].includes(e.key)) {e.preventDefault();step(e.key==='ArrowRight'?1:-1)}
  };

  // 共享网格仅在每帧投影一次，保证左右两个视窗的旋转、缩放与平移严格同步。
  /** 合并高频交互事件，仅在面板处于视口内时通过 requestAnimationFrame 调度重绘。 */
  function request() {
    if (!onscreen || frame) return;
    frame=requestAnimationFrame(draw);
  }
  /** 执行正交相机旋转投影、背面/退化面剔除与明暗计算，再分别提交至左右视窗光栅化。 */
  function draw() {
    frame=0;
    const c=panes[0].canvas;
    if (!c.clientWidth) return;
    const ratio=Math.min(2,Math.max(1.5,devicePixelRatio));
    const w=Math.round(c.clientWidth*ratio),h=Math.round(c.clientHeight*ratio);
    const k=Math.min(w,h)*.80*scale/whole.extent;
    const ca=Math.cos(angle),sa=Math.sin(angle),ct=Math.cos(tilt),st=Math.sin(tilt);
    const triangles=[];
    let spanX=0,spanY=0;
    for(const f of d.mesh) {
      const id=f.geometry_face_id;
      const v=f.vertices.map(([x,y,z])=>{
        x-=focus[0];y-=focus[1];z-=focus[2];
        const dep=-x*sa+z*ca;
        const sx=(x*ca+z*sa)*k, sy=-(y*ct+dep*st)*k;
        spanX=Math.max(spanX,Math.abs(sx));spanY=Math.max(spanY,Math.abs(sy));
        return [w*(.5+panX)+sx,h*(.5+panY)+sy,(dep*ct-y*st)*k];
      });
      for(const [i,j,l] of f.triangles) {
        const a=v[i],b=v[j],p=v[l];
        const x=b[0]-a[0],y=b[1]-a[1],z=b[2]-a[2];
        const u=p[0]-a[0],t=p[1]-a[1],r=p[2]-a[2];
        const nz=x*t-y*u;
        if(Math.abs(nz)<1e-7) continue;
        const shade=Math.abs(nz)/Math.hypot(y*r-z*t,z*u-x*r,nz);
        triangles.push({id,a,b,p,shade});
      }
    }
    // 初始整件视角下若旋转后投影超出视窗 92% 边界，自动按比例微缩并立即重绘一次，防止切边
    const margin=Math.min(1,.46*w/spanX,.46*h/spanY);
    if(scale===1 && focus===whole.center && margin<1) {
      scale=margin;
      draw();
      return;
    }
    for(const pane of panes) render(pane,triangles,w,h,active,solo);
  }
  // 为左右画布绑定同步交互：拖动旋转、Shift+拖动平移、滚轮缩放、点击通过 front 缓冲拾取面号
  for(const pane of panes) {
    const canvas=pane.canvas;
    canvas.onpointerdown=e=>{
      canvas.setPointerCapture(e.pointerId);
      drag={x:e.clientX,y:e.clientY,angle,tilt,panX,panY,pan:e.shiftKey};
    };
    canvas.onpointermove=e=>{
      if(!drag)return;
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if(Math.abs(dx)+Math.abs(dy)<3&&!drag.moved)return;
      drag.moved=true;
      if(drag.pan){panX=drag.panX+dx/canvas.clientWidth;panY=drag.panY+dy/canvas.clientHeight}
      else {angle=drag.angle+dx*.009;tilt=drag.tilt-dy*.009}
      request();
    };
    canvas.onpointercancel=()=>{drag=null};
    canvas.onpointerup=e=>{
      const moved=drag?.moved;drag=null;
      if(moved||!pane.front)return;
      const rect=canvas.getBoundingClientRect();
      const x=Math.floor((e.clientX-rect.left)*canvas.width/rect.width);
      const y=Math.floor((e.clientY-rect.top)*canvas.height/rect.height);
      const i=pane.front[y*canvas.width+x];
      if(i) {
        if (d.batch) {
          const hits=groups.filter(g=>g.faces.includes(i));
          const match=hits.find(g=>g.family && g.family===bucket)||
            hits.find(g=>g.status==='not_grouped')||hits.find(g=>pane.original && g.stage==='raw')||hits[0];
          if (match) choose(match,true);
          else {select.value='status';change(true)}
          get('.hit').textContent='Situs 面 '+(d.face_situs[i]??'—')+' · 几何面 '+i+
            ' · 原始 '+d.raw_names[i]+' → '+(hits.filter(g=>g.stage==='current')
              .map(g=>g.id+' '+g.name+'（'+labels[g.status]+'）').join('、')||'未分组');
          return;
        }
        get('.hit').textContent='Situs 面 '+(d.face_situs[i]??'—')+' · 几何面 '+i+
          ' · 原始 '+d.raw_face_classes[i]+' → 当前 '+d.face_classes[i]+' · '+labels[d.face_statuses[i]];
      }
    };
    canvas.onwheel=e=>{
      e.preventDefault();
      scale=Math.max(.25,Math.min(200,scale*Math.exp(-e.deltaY*.0015)));request();
    };
  }
  // 监听面板可见性与画布尺寸变化：离屏时不渲染以节省 CPU，回屏或窗口缩放时自动重绘
  const observer=new IntersectionObserver(([entry])=>{onscreen=entry.isIntersecting;if(onscreen)request()});
  const resize=new ResizeObserver(request);
  observer.observe(box);
  resize.observe(panes[0].canvas);
  bucket=get('.tabs button')?.dataset.tab;
  if (d.batch) get('.overview').onclick=()=>{
    bucket=get('.tabs button')?.dataset.tab;
    search.value='';
    select.value='status';
    change();
  };
  if (bucket&&!d.batch) choose(buckets.get(bucket)[0]); else change();
  return ()=>{
    onscreen=false;
    observer.disconnect();
    resize.disconnect();
    cancelAnimationFrame(frame);
    for(const pane of panes) {
      pane.front=null;
      pane.canvas.width=pane.canvas.height=0;
    }
  };
}
// 初始化单页评估报告中的全部内嵌零件面板（批量复核页中 records 为空数组，由 batch_review.js 按需调用 panel）
records.forEach(panel);
// 绑定评估报告明细表中的“定位 / 定位面组”按钮，点击后切换至对应面组并平滑滚动到视窗
for(const button of document.querySelectorAll('.group-pick')) {
  button.onclick=()=>{
    const select=document.querySelector('#review'+button.dataset.viewer+' .groups');
    select.value=button.dataset.group;
    select.dispatchEvent(new Event('change'));
    select.scrollIntoView({behavior:'smooth',block:'center'});
  };
}
