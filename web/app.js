'use strict';
const byId = id => document.getElementById(id);
const fmt = (n,d=2) => Number(n).toLocaleString('es-PE',{minimumFractionDigits:d,maximumFractionDigits:d});
const percent = (n,d=1) => fmt(n*100,d)+'%';
const put = (id,value) => byId(id).textContent=value;
const SVG='http://www.w3.org/2000/svg';
const colors={text:'#a5b0c7',grid:'#324056',mint:'#58e6b6',red:'#ff8594'};
let fields={};
function s(parent,tag,attrs={},text='') { const node=document.createElementNS(SVG,tag);Object.entries(attrs).forEach(([k,v])=>node.setAttribute(k,v));node.textContent=text;parent.appendChild(node);return node; }
async function request(url,options={}){const res=await fetch(url,options);const body=await res.json();if(!res.ok)throw new Error(body.error || 'No se pudo completar la solicitud');return body;}
function chart(svg,data){
 svg.replaceChildren(); const left=44,top=14,w=399,h=160;
 for(let i=0;i<=4;i++){const p=i/4;const x=left+w*p,y=top+h-h*p;s(svg,'line',{x1:x,y1:top,x2:x,y2:top+h,stroke:colors.grid});s(svg,'line',{x1:left,y1:y,x2:left+w,y2:y,stroke:colors.grid});s(svg,'text',{x,y:top+h+16,fill:colors.text,'font-size':'10','text-anchor':'middle'},fmt(p,2));s(svg,'text',{x:left-9,y:y+4,fill:colors.text,'font-size':'10','text-anchor':'end'},fmt(p,2));}
 const path='M'+data.map(([x,y])=>[left+x*w,top+h-y*h].join(',')).join(' L');
 s(svg,'path',{d:'M'+left+','+(top+h)+' L'+(left+w)+','+top,stroke:colors.text,'stroke-width':1.5,'stroke-dasharray':'6 4',fill:'none'});
 s(svg,'path',{d:path+' L'+(left+w)+','+(top+h)+' Z',fill:colors.mint,'fill-opacity':.09});
 s(svg,'path',{d:path,stroke:colors.mint,'stroke-width':3,'stroke-linecap':'round','stroke-linejoin':'round',fill:'none'});
 s(svg,'text',{x:left+w/2,y:211,fill:colors.text,'font-size':11,'text-anchor':'middle'},'Tasa de falsos positivos');
 s(svg,'text',{x:12,y:12,fill:colors.text,'font-size':10},'TPR');
}
function displayReport(report){
 const d=report.dataset,m=report.model,b=report.baseline;
 put('auc',fmt(m.roc_auc,3));put('f1',fmt(m.f1,3));put('recall',percent(m.recall));put('customers',d.customers.toLocaleString('es-PE'));
 put('test-size',d.test.toLocaleString('es-PE')+' test');put('threshold','τ '+fmt(m.threshold,2));
 const [[tn,fp],[fn,tp]]=m.confusion; put('tn',tn);put('fp',fp);put('fn',fn);put('tp',tp);
 chart(byId('roc'),report.roc);
 const tbody=byId('compare');tbody.replaceChildren();
 const rows=[['ROC AUC','roc_auc'],['Average precision','average_precision'],['Accuracy','accuracy'],['Precisión','precision'],['Recall','recall'],['F1','f1'],['Brier (menor es mejor)','brier']];
 for(const [label,key] of rows){const tr=document.createElement('tr');for(const val of [label,fmt(m[key],3),fmt(b[key],3)]){const td=document.createElement('td');td.textContent=val;tr.appendChild(td);}tbody.appendChild(tr);}
 put('status','Entrenamiento completado · '+d.train.toLocaleString('es-PE')+' entrenamiento · '+d.validation.toLocaleString('es-PE')+' validación · '+d.test.toLocaleString('es-PE')+' prueba · Prevalencia '+percent(d.churn_rate));
}
function buildForm(){
 const container=byId('fields');container.replaceChildren();
 for(const [key,spec] of Object.entries(fields)){
  const label=document.createElement('label'),title=document.createElement('span');title.textContent=spec.label;label.appendChild(title);
  const input=document.createElement(spec.kind==='category'?'select':'input');input.id='field-'+key;input.name=key;input.required=true;
  if(spec.kind==='category'){for(const [value,text] of Object.entries(spec.choices)){const option=document.createElement('option');option.value=value;option.textContent=text;input.appendChild(option);}}
  else {input.type='number';input.min=spec.min;input.max=spec.max;input.step=spec.kind==='integer'?'1':'any';}
  input.value=spec.default;label.appendChild(input);container.appendChild(label);
 }
}
function drawGauge(p,t){
 const svg=byId('gauge');svg.replaceChildren();const left=8,w=444,y=15;
 s(svg,'rect',{x:left,y,width:w,height:8,rx:4,fill:'#2c354b'});s(svg,'rect',{x:left,y,width:w*p,height:8,rx:4,fill:p>=t?colors.red:colors.mint});
 s(svg,'line',{x1:left+w*t,y1:5,x2:left+w*t,y2:31,stroke:'#e7e9ff','stroke-width':2});s(svg,'text',{x:left+w*t,y:39,fill:colors.text,'font-size':10,'text-anchor':'middle'},'Umbral');
}
function drawExplanation(items){
 const svg=byId('explanation');svg.replaceChildren();const center=230,max=Math.max(.01,...items.map(i=>Math.abs(i.value)));s(svg,'line',{x1:center,y1:8,x2:center,y2:343,stroke:colors.grid});
 items.forEach((item,idx)=>{const y=8+idx*37,v=item.value,len=Math.abs(v)*205/max;
 s(svg,'text',{x:2,y:y+10,fill:colors.text,'font-size':'11'},item.label);
 s(svg,'text',{x:455,y:y+10,fill:colors.text,'font-size':'11','text-anchor':'end'},(v>0?'+':'')+fmt(v,3));
 s(svg,'rect',{x:v>=0?center:center-len,y:y+16,width:Math.max(0,len),height:12,rx:4,fill:v>=0?colors.red:colors.mint});
 });
}
async function predict(){
 const payload={};Object.entries(fields).forEach(([key,spec])=>{const value=byId('field-'+key).value;payload[key]=spec.kind==='category'?value:Number(value);});
 const btn=byId('profile').querySelector('button[type=submit]');btn.disabled=true;
 try {
  const result=await request('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const high=result.classification==='alto';
  put('probability',percent(result.probability));byId('probability').classList.toggle('high',high);
  put('risk-badge',high?'SOBRE UMBRAL':'BAJO UMBRAL');put('base-prob',percent(result.base_probability));put('risk-threshold',percent(result.threshold));
  put('recommendation',high?'Perfil simulado priorizado para revisión humana. Explora factores para formular una hipótesis de retención.':'Perfil simulado por debajo del umbral elegido; no descarta el abandono.');
  drawGauge(result.probability,result.threshold);drawExplanation(result.contributions);
 } catch(e) {put('recommendation',e.message);}
 finally{btn.disabled=false;}
}
async function init(){
 try{
 const [report,schema]=await Promise.all([request('/api/report'),request('/api/schema')]);fields=schema;displayReport(report);buildForm();
 byId('profile').addEventListener('submit',e=>{e.preventDefault();predict();});byId('reset').addEventListener('click',()=>{buildForm();predict();});
 await predict();
 }catch(e){put('status','Error iniciando el modelo: '+e.message);byId('status').classList.add('error');}
}
document.querySelectorAll('nav a').forEach(a=>a.addEventListener('click',()=>{document.querySelectorAll('nav a').forEach(other=>other.classList.remove('active'));a.classList.add('active');}));
init();
