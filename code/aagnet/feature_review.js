// Offline, one independent review panel per model. Face IDs share the geometry namespace.
'use strict';
const records = JSON.parse(document.querySelector('#viewer-data').textContent);
const labels = JSON.parse(document.querySelector('#review-labels').textContent);
const style = getComputedStyle(document.documentElement);
const color = key => style.getPropertyValue('--' + key).trim();
const statusColors = {
  raw_neural_prediction:color('raw'), geometry_checks_passed:color('pass'),
  needs_review:color('pending'), hole_label_rejected:color('rejected'),
  not_grouped:color('neutral'), reference:'#9060cd'
};
Object.assign(labels, {
  raw_neural_prediction:'原始预测', geometry_checks_passed:'几何通过', needs_review:'待复核',
  hole_label_rejected:'否决孔标签', not_grouped:'未分组', reference:'参考'
});
const stages = {current:'当前', raw:'原始', previous:'上轮', reference:'参考'};
const palette = {...statusColors, through_hole:'#387fe1', stock:'#aabbd0', outer_profile:color('pass'),
  triangular_through_slot:'#9060cd', circular_through_slot:'#099d9f', external_cylinder:color('rejected')};
function paint(key) {
  if (!palette[key]) {
    const cycle=['#5872c1','#8e63b7','#429d78','#b59135','#6b9e45','#c27b43','#6e74a7','#ac8a59','#1a9f9a','#ba5590','#75a24c','#cf7152','#6f8f72'];
    palette[key]=cycle[Object.keys(palette).length%cycle.length];
  }
  return palette[key];
}
function node(tag, text, cls) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function mark(tint) {
  const el = node('i','','mark');
  el.style.background = tint;
  return el;
}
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
// Keep the closest visible and selected surfaces separately. Sorting whole
// triangles by their centroids produces stripes on large faces with holes.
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
  for (const {id,a,b,p,shade} of triangles) {
    const selected=ids.has(id);
    if (solo&&!selected) continue;
    const tint=active ? (selected?pane.tint:'#c4d1e1') : paint(pane.tags[id]);
    const light=selected ? .94+.06*shade : .73+.27*shade;
    const [red,green,blue]=components(tint).map(c=>Math.round(c*light));
    const x1=b[0]-a[0], y1=b[1]-a[1], x2=p[0]-a[0], y2=p[1]-a[1];
    const det=x1*y2-x2*y1, du=y2/det, dv=-y1/det;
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
  const accent=active ? components(pane.tint) : null;
  for (let i=0;i<front.length;i++) {
    const id=front[i];
    if (!id) continue;
    const ghost=highlight[i]&&!ids.has(id);
    const edge=front[i-1]!==id || front[i-w]!==id ||
      (ghost&&(!highlight[i-1]||!highlight[i-w]));
    if (!ghost&&!edge) continue;
    for (let j=0;j<3;j++) {
      const k=i*4+j;
      if (ghost) pixels[k]=pixels[k]*.4+accent[j]*.6;
      if (edge) pixels[k]*=.74;
    }
  }
  pane.front=front;
  context.putImageData(image,0,0);
}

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
  }
  let bucket, visible=[], active=null, solo=false, selected=new Set(), related=new Set();
  let angle, tilt, focus, scale, panX, panY, drag, frame, onscreen=false;
  function reset() {
    angle=-.48; tilt=.42; focus=whole.center; scale=1; panX=panY=0;
  }
  function locate() {
    const region = d.mesh.filter(f=>selected.has(f.geometry_face_id));
    if (!region.length) return;
    const target = bounds(region);
    focus=target.center; scale=whole.extent/target.extent; panX=panY=0;
    request();
  }
  function updateList() {
    for (const b of get('.tabs').children) b.classList.toggle('active',b.dataset.tab===bucket);
    const q=search.value.trim().toLowerCase();
    visible=(buckets.get(bucket)||[]).filter(g=>groupTitle(g).toLowerCase().includes(q));
    list.replaceChildren();
    for (const g of visible) {
      const row=node('button','','row');
      const tint=paint(g.status);
      row.style.setProperty('--accent',tint);
      row.classList.toggle('pending',g.status==='needs_review');
      row.classList.toggle('active',active===g);
      row.append(mark(tint),node('code',g.id),node('span',g.name),node('small',g.faces.length+' 面'));
      row.onclick=()=>choose(g);
      list.append(row);
    }
    if (!visible.length) list.append(node('p','无匹配面组'));
    get('.nav span').textContent=(visible.indexOf(active)+1)+' / '+visible.length;
    get('.prev').disabled=get('.next').disabled=!visible.length;
    const row=get('.row.active');
    if (row) {
      const r=row.getBoundingClientRect(), l=list.getBoundingClientRect();
      if (r.top<l.top) list.scrollTop+=r.top-l.top;
      if (r.bottom>l.bottom) list.scrollTop+=r.bottom-l.bottom;
    }
  }
  function change() {
    active=groups[select.value]||null;
    selected=new Set(active?.faces||[]);
    const sources=raw.filter(g=>g.faces.some(i=>selected.has(i)));
    related=new Set(sources.flatMap(g=>g.faces));
    if (!related.size) related=selected;
    const info=get('.pick');
    info.replaceChildren();
    if (active) {
      bucket=active.bucket;
      if (!visible.includes(active)) search.value='';
      const ids=active.faces.map(i=>d.face_situs[i]??'—').join('、');
      info.append(node('b',groupTitle(active)+'　'+labels[active.status]),
        node('div','Situs 面 '+ids+'　·　几何面 '+active.faces.join('、')));
      if (sources.length) info.append(node('div','关联原始组 '+sources.map(g=>g.id).join('、')));
      if (active.issues?.length) info.append(node('div',active.issues.join('，')));
    } else info.textContent='从特征列表选择面组，或点击模型查看面号和预测标签。';
    info.append(node('div','','hit'));
    solo=false;
    get('.solo').setAttribute('aria-pressed','false');
    get('.solo').disabled=get('.locate').disabled=!active;
    updateList();
    reset();
    for (const pane of panes) {
      pane.tags=pane.original ? d.raw_face_classes : channels[select.value] || d.face_classes;
      pane.ids=pane.original ? related : selected;
      pane.tint=pane.original ? color('raw') : active && paint(active.status);
      pane.legend.replaceChildren();
      function key(name,tint) {
        const el=node('span','');
        el.append(mark(tint),name);
        pane.legend.append(el);
      }
      if (active) key(pane.original ? (sources.length?'关联原始组':'对应面') : groupTitle(active),pane.tint);
      else for (const tag of new Set(Object.values(pane.tags))) key(labels[tag]||tag,paint(tag));
    }
    request();
  }
  function choose(g) {
    if (!g) return;
    select.value=String(g.index);
    change();
  }
  function step(dir) {
    const at=visible.indexOf(active);
    choose(visible[at<0 ? 0 : (at+dir+visible.length)%visible.length]);
  }
  for (const key of ['needs_review','geometry_checks_passed','hole_label_rejected','raw_neural_prediction','raw','previous','reference']) {
    if (!buckets.has(key)) continue;
    const name=({geometry_checks_passed:'通过',hole_label_rejected:'否决',raw_neural_prediction:'预测'})[key]||stages[key]||labels[key];
    const b=node('button',name+' '+buckets.get(key).length);
    b.dataset.tab=key;
    b.onclick=()=>{search.value=''; choose(buckets.get(key)[0])};
    get('.tabs').append(b);
  }
  get('.prev').onclick=()=>step(-1);
  get('.next').onclick=()=>step(1);
  search.oninput=()=>{updateList();if(visible.length)choose(visible[0])};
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

  // Project the shared mesh once so rotation and zoom coincide in both views.
  function request() {
    if (!onscreen || frame) return;
    frame=requestAnimationFrame(draw);
  }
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
    const margin=Math.min(1,.46*w/spanX,.46*h/spanY);
    if(scale===1 && focus===whole.center && margin<1) {
      scale=margin;
      draw();
      return;
    }
    for(const pane of panes) render(pane,triangles,w,h,active,solo);
  }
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
        get('.hit').textContent='Situs 面 '+(d.face_situs[i]??'—')+' · 几何面 '+i+
          ' · 原始 '+d.raw_face_classes[i]+' → 当前 '+d.face_classes[i]+' · '+labels[d.face_statuses[i]];
      }
    };
    canvas.onwheel=e=>{
      e.preventDefault();
      scale=Math.max(.25,Math.min(200,scale*Math.exp(-e.deltaY*.0015)));request();
    };
  }
  new IntersectionObserver(([entry])=>{onscreen=entry.isIntersecting;if(onscreen)request()}).observe(box);
  new ResizeObserver(request).observe(panes[0].canvas);
  bucket=get('.tabs button')?.dataset.tab;
  if (bucket) choose(buckets.get(bucket)[0]); else change();
}
records.forEach(panel);
for(const button of document.querySelectorAll('.group-pick')) {
  button.onclick=()=>{
    const select=document.querySelector('#review'+button.dataset.viewer+' .groups');
    select.value=button.dataset.group;
    select.dispatchEvent(new Event('change'));
    select.scrollIntoView({behavior:'smooth',block:'center'});
  };
}
