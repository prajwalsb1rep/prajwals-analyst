import React,{useMemo,useState} from 'react';
import {insightGroups} from './insight-model.js';
type Item={label:string,value:number};
type Visual={title:string,unit:string,items:Item[]};
function formatValue(n:number,unit:string,currency:string|null){
  const fmt=new Intl.NumberFormat(currency==='INR'?'en-IN':undefined,{maximumFractionDigits:2,...(unit==='money'&&currency?{style:'currency',currency}: {})});
  return fmt.format(n)+(unit==='percent'||unit==='percentChange'?'%':'');
}
function Evidence({visual,currency}:{visual:Visual,currency:string|null}){
  const {items,unit,title}=visual;
  const signed=items.some(x=>x.value<0),bounded=unit==='percent'&&items.every(x=>x.value>=0&&x.value<=100),max=Math.max(...items.map(x=>Math.abs(x.value)),bounded?100:0,1e-12);
  return <div className="evidence-visual" role="group" aria-label={title}><div className="evidence-title">{title}{unit==='money'&&!currency&&<small> · source units</small>}</div>
    {items.map((item,i)=><div className="evidence-row" key={i}><div className="evidence-label"><span>{item.label}</span><strong>{formatValue(item.value,unit,currency)}</strong></div>{items.length>1&&<div className={'evidence-track '+(signed?'signed':'')} aria-hidden="true">{signed&&<i className="zero-axis"/>}<span className={item.value<0?'negative':''} style={{width:(Math.abs(item.value)/max*(signed?50:100))+'%',left:signed?(item.value<0?50-Math.abs(item.value)/max*50:50)+'%':'0%'}}/></div>}</div>)}
    {signed&&<small className="evidence-foot">Negative values extend left of zero.</small>}
  </div>
}
const symbol:Record<string,string>={Risk:'!',Opportunity:'↗',Performance:'↔','Data quality':'◇',Observation:'·'};
const tone:Record<string,string>={Risk:'risk',Opportunity:'opportunity',Performance:'performance','Data quality':'quality',Observation:'observation'};
export function InsightsPanel({result}:{result:any}){
  const {items,counts}=useMemo(()=>insightGroups(result.insights||[]),[result]);const [filter,setFilter]=useState('All');const [showAll,setShowAll]=useState(false);
  const currency=result.metrics.find((m:any)=>m.format==='money'&&m.currency)?.currency||null;
  const filtered=items.filter((s:any)=>filter==='All'||s.group===filter);
  const visible=showAll?filtered:filtered.slice(0,6);
  return <section className="visual-insights" aria-label="Visual executive insights">
    <div className="insights-intro"><div><div className="eyebrow">EXECUTIVE INTELLIGENCE</div><h2>What matters most</h2><p>See the evidence, understand the implication, decide what to investigate next.</p></div><span className="insights-count">{items.length} findings</span></div>
    <div className="insight-filters" role="group" aria-label="Filter findings">
      {[{label:'All',count:items.length},...counts].map((g:any)=><button key={g.label} className={'insight-filter '+(filter===g.label?'selected':'')} aria-pressed={filter===g.label} onClick={()=>{setFilter(g.label);setShowAll(false)}}><span className={'filter-dot '+(tone[g.label]||'observation')} aria-hidden="true"/><span>{g.label}</span><strong>{g.count}</strong></button>)}
    </div>
    <div className="section-label">FINDINGS <span>Showing {visible.length} of {filtered.length} · select a category to focus</span></div>
    <div className="insight-card-grid">{visible.map((s:any)=><article className={'panel visual-insight '+tone[s.group]} key={s.index}><div className="visual-insight-heading"><span className="insight-symbol" aria-hidden="true">{symbol[s.group]}</span><div><small className="finding-priority">{s.group}</small><h3>{s.title}</h3></div></div>
      {s.visual?<Evidence visual={s.visual} currency={currency}/>:<p className="text-evidence">{s.detail}</p>}
      {s.action&&<div className="insight-action"><small>RECOMMENDED INVESTIGATION</small><p>{s.action}</p></div>}
      {s.visual&&<details className="insight-details"><summary>Why this matters · evidence & context</summary><p>{s.detail}</p></details>}
    </article>)}</div>
    {!visible.length&&<article className="panel"><p>No findings in this category.</p></article>}
    {filtered.length>6&&<button className="ghost insight-more" onClick={()=>setShowAll(!showAll)}>{showAll?'Show fewer findings':'Show '+(filtered.length-6)+' more findings'}</button>}
    <p className="insight-disclaimer">Findings describe the uploaded data. Categories are not calibrated risk scores, and recommendations are investigations, not causal conclusions.</p>
  </section>
}
