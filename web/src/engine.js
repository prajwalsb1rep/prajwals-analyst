import {paidMedia,domainAnalysis} from './intelligence.js';
import {registry} from './metrics.js';
import {cleanRows,commerce} from './business.js';
export function analyze(csv) {
  if(typeof csv!=="string" || !csv.trim()) throw Error("The file is empty. Upload a CSV with a header and data rows.");
  csv=csv.replace(/^\uFEFF/,"");
  if(csv.includes("\u0000")||csv.includes("\uFFFD"))throw Error("The file contains unsupported characters. Save it as UTF-8 CSV.");
  const parse=(delimiter)=>{
    const rows=[];let row=[],value="",quoted=false,closed=false;
    const push=()=>{row.push(value);value="";closed=false};
    const finish=()=>{push();if(row.some(v=>v.trim()!==""))rows.push(row);row=[]};
    for(let i=0;i<csv.length;i++){
      const c=csv[i];
      if(quoted){if(c==='"'){if(csv[i+1]==='"'){value+='"';i++}else{quoted=false;closed=true}}else value+=c;continue}
      if(c===delimiter){push();continue}
      if(c==="\n"||c==="\r"){if(c==="\r"&&csv[i+1]==="\n")i++;finish();continue}
      if(closed){if(c===" "||c==="\t")continue;throw Error("Invalid character after quoted field.")}
      if(c==='"'){if(value!=="")throw Error("Unexpected quote in an unquoted field.");quoted=true;continue}
      value+=c;
    }
    if(quoted)throw Error("A quoted CSV field is not closed.");
    if(row.length||value||closed)finish();
    return rows;
  };
  let rows, lastError;
  const candidates=[];
  for(const delimiter of [",",";","\t"]){try{let r=parse(delimiter);if(r.length>1&&r[0].length&&r.slice(1).every(x=>x.length===r[0].length))candidates.push(r)}catch(e){lastError=e}}
  candidates.sort((a,b)=>b[0].length-a[0].length);
  rows=candidates[0];
  if(!rows)throw Error(lastError?.message||"No consistent data rows found. Check your CSV header and delimiters.");
  // Do not accept a one-column fallback if the file has an obvious delimiter in the header.
  if(rows[0].length===1&&/[;,\t]/.test(csv.split(/\r?\n/)[0])&&!csv.startsWith('"'))throw Error("Some rows have a different number of columns.");
  let headers=rows.shift().map(v=>v.trim());
  if(headers.some(x=>!x)||new Set(headers.map(x=>x.toLowerCase())).size!==headers.length)throw Error("Column names must be nonempty and unique.");
  if(headers.length>200||rows.length>250000||headers.length*rows.length>2000000)throw Error("This preview supports up to 200 columns, 250,000 rows and 2 million cells. Try a smaller export.");
  const cleaned=cleanRows(headers,rows); rows=cleaned.rows;
  const norm=s=>s.toLowerCase().replace(/[^a-z0-9]+/g," ").trim();
  const missing=x=>["","null","n/a","nan"].includes(x.trim().toLowerCase());
  const numeric=x=>{
    x=x.trim();if(missing(x))return null;
    if(/^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$/.test(x)||/^[+-]?\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d+)?$/.test(x))x=x.replace(/,/g,"");
    if(!/^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(x))return null;
    const n=Number(x);return Number.isFinite(n)?n:null;
  };
  const date=x=>{
    const m=x.trim().match(/^(\d{4})-(\d{2})-(\d{2})(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/);
    if(!m)return null;
    const key=m[1]+"-"+m[2]+"-"+m[3], d=new Date(key+"T00:00:00Z");
    return Number.isFinite(+d)&&d.toISOString().slice(0,10)===key?key:null;
  };
  const profiles=headers.map((name,i)=>{
    const values=rows.map(r=>r[i]),present=values.filter(v=>!missing(v)),n=norm(name);
    const isId=/(^| )(id|identifier|email|phone|zip|postal|sku|uid|code)( |$)/.test(n)||/^(customer|order|user|employee|product|transaction|campaign)id$/.test(n);
    const nums=present.filter(v=>numeric(v)!==null).length,dates=present.filter(v=>date(v)!==null).length;
    const type=isId?"identifier":present.length&&dates===present.length?"date":present.length&&nums===present.length?"number":"category";
    const role=/^(revenue|total revenue|sales revenue|net revenue|gross revenue)$/.test(n)?"revenue":/^(spend|ad spend|advertising spend|marketing spend|ad cost)$/.test(n)?"spend":/^(impressions|clicks|conversions)$/.test(n)?n:null;
    return {name,i,type,role:type==="number"?role:null,missing:values.length-present.length,distinct:new Set(present).size};
  });
  const nums=profiles.filter(p=>p.type==="number"),cats=profiles.filter(p=>p.type==="category"&&p.distinct>0&&p.distinct<=100),dates=profiles.filter(p=>p.type==="date");
  const duplicates=rows.length-new Set(rows.map(r=>JSON.stringify(r))).size;
  const missingCells=profiles.reduce((n,p)=>n+p.missing,0);
  const quality={missingCells,duplicates,cleaning:cleaned.log,completeness:100*(1-missingCells/(rows.length*headers.length))};
  const business=commerce(headers,rows,profiles,cleaned.log,numeric,date)||paidMedia(headers,rows,numeric,date)||domainAnalysis(headers,rows,numeric);
  if(business){const q=[]; if(cleaned.log.removed)q.push({title:"Duplicate order rows cleaned",detail:cleaned.log.removed+" exact duplicate rows removed because the remaining explicit order keys were unique.",priority:"Data quality",action:"Keep the original export for traceability."});if(missingCells)q.push({title:"Missing data retained",detail:missingCells+" missing cells were not imputed. Metrics with incomplete financial inputs are withheld.",priority:"Data quality"});return {...business,rows:rows.length,columns:headers.length,profiles,quality,insights:[...business.insights,...q]};}
  const metrics=[{label:"Records",value:rows.length,format:"integer",note:"Cleaned rows; ambiguous duplicates retained"},{label:"Columns",value:headers.length,format:"integer",note:"Detected fields"},{label:"Completeness",value:quality.completeness,format:"percent",note:"Nonempty data cells"}];
  const find=r=>{const ps=nums.filter(p=>p.role===r);return ps.length===1?ps[0]:null};
  const sum=p=>{let n=0;for(const r of rows){const v=numeric(r[p.i]);if(v===null)return null;n+=v}return Number.isFinite(n)?n:null};
  const roleSums={};
  const context=registry(headers,rows,numeric);
  const hasRisk=duplicates>0||rows.some(r=>r.some((v,i)=>profiles[i].type==="category"&&/^(grand total|total|summary)$/i.test(v)));
  for(const r of ["revenue","spend","impressions","clicks","conversions"]){const p=find(r);if(p){const v=sum(p);if(!hasRisk&&context.comparable&&v!==null&&rows.every(row=>numeric(row[p.i])>=0)){roleSums[r]=v;metrics.push({label:p.name,value:v,format:"number",note:"Sum · "+p.name+" · assumes additive rows"})}}}
  const ratio=(label,a,b,scale,format)=>{if(roleSums[a]!==undefined&&roleSums[b]>0&&Number.isFinite(roleSums[a]/roleSums[b]*scale))metrics.push({label,value:roleSums[a]/roleSums[b]*scale,format,note:"Sum("+find(a).name+") / Sum("+find(b).name+") · inferred; confirm grain and units"})};
  // Business ratios are computed only through the guarded domain engine.
  const charts=[],insights=[];
  if(duplicates)insights.push({title:"Duplicate rows detected",detail:duplicates+" exact duplicate row(s) retained. Confirm whether they represent repeated events before removing them."});
  if(missingCells)insights.push({title:"Missing values detected",detail:missingCells+" empty or missing-marker cells. They have not been imputed."});
  if(Object.keys(roleSums).length)insights.push({title:"Business metrics inferred",detail:"Recognized explicitly named additive fields. Totals and ratios assume comparable row grain and units; currency is not assumed."});
  const selected=nums.filter(p=>p.distinct>1).slice(0,6);
  for(const p of selected){
    const vals=rows.map(r=>numeric(r[p.i])).filter(v=>v!==null);
    if(!vals.length)continue;
    const sorted=vals.slice().sort((a,b)=>a-b),min=sorted[0],max=sorted[sorted.length-1];
    if(!Number.isFinite(max-min))continue;
    const mean=vals.reduce((a,b)=>a+b/vals.length,0);
    if(Number.isFinite(mean)&&charts.length<12){
      const bins=Array(8).fill(0),step=(max-min)/8;
      if(step>0){for(const v of vals)bins[Math.min(7,Math.floor((v-min)/step))]++;charts.push({kind:"bar",title:p.name+" distribution",subtitle:"Record count by numeric interval",labels:bins.map((_,i)=>Number((min+i*step).toPrecision(5))+" – "+Number((min+(i+1)*step).toPrecision(5))),values:bins})}
      const median=sorted[Math.floor((sorted.length-1)/2)]/2+sorted[Math.ceil((sorted.length-1)/2)]/2;
      const q1=sorted[Math.floor((sorted.length-1)*.25)],q3=sorted[Math.floor((sorted.length-1)*.75)],iqr=q3-q1;
      const outliers=vals.length>=8&&iqr>0?vals.filter(v=>v<q1-1.5*iqr||v>q3+1.5*iqr).length:0;
      if(insights.length<8)insights.push({title:p.name+" · distribution",detail:"Median "+Number(median.toPrecision(6))+", mean "+Number(mean.toPrecision(6))+". "+(outliers?outliers+" potential outlier(s) by the 1.5× IQR rule.":"Observed range "+min+" to "+max+".")});
    }
  }
  for(const p of cats.slice(0,4)){
    const counts=new Map();
    for(const row of rows){const v=missing(row[p.i])?"(Missing)":row[p.i];counts.set(v,(counts.get(v)||0)+1)}
    const groups=[...counts].sort((a,b)=>b[1]-a[1]),top=groups.slice(0,10);
    if(groups.length>10)top.push(["Remaining categories",groups.slice(10).reduce((s,x)=>s+x[1],0)]);
    charts.unshift({kind:"bar",title:p.name+" breakdown",subtitle:"Record counts · top categories",labels:top.map(x=>x[0]),values:top.map(x=>x[1])});
    if(insights.length<10)insights.push({title:p.name+" · leading category",detail:groups[0][0]+" accounts for "+(groups[0][1]/rows.length*100).toFixed(1)+"% of source records."});
  }
  if(dates.length){
    const p=dates[0],groups=new Map();
    for(const row of rows){const d=date(row[p.i]);if(d){const month=d.slice(0,7);groups.set(month,(groups.get(month)||0)+1)}}
    const series=[...groups].sort((a,b)=>a[0].localeCompare(b[0]));
    if(series.length<=240)charts.unshift({kind:"line",title:"Records over time",subtitle:"Observed months · "+p.name+" · missing dates excluded",labels:series.map(x=>x[0]),values:series.map(x=>x[1])});
  }
  if(selected.length>=2){
    const a=selected[0],b=selected[1],pairs=rows.map(r=>[numeric(r[a.i]),numeric(r[b.i])]).filter(x=>x.every(v=>v!==null));
    if(pairs.length>=3){
      const mx=pairs.reduce((s,x)=>s+x[0]/pairs.length,0),my=pairs.reduce((s,x)=>s+x[1]/pairs.length,0);
      let xx=0,yy=0,xy=0;for(const [x,y] of pairs){xx+=(x-mx)**2;yy+=(y-my)**2;xy+=(x-mx)*(y-my)}
      const r=xy/Math.sqrt(xx*yy);
      if(Number.isFinite(r))insights.push({title:"Relationship: "+a.name+" vs "+b.name,detail:"Pearson r = "+Math.max(-1,Math.min(1,r)).toFixed(2)+" across "+pairs.length+" paired records. Association is not causation."});
      const step=Math.max(1,Math.ceil(pairs.length/1000));charts.push({kind:"scatter",title:a.name+" vs "+b.name,subtitle:"Paired observations · "+(step>1?"systematic display sample":"all complete pairs"),xName:a.name,yName:b.name,points:pairs.filter((_,i)=>i%step===0)});
    }
  }
  if(!charts.length)charts.push({kind:"bar",title:"Column completeness",subtitle:"Nonmissing records per field",labels:profiles.slice(0,20).map(p=>p.name),values:profiles.slice(0,20).map(p=>rows.length-p.missing)});
  if(!insights.length)insights.push({title:"Exploratory analysis",detail:"The data does not establish a business domain. Review the detected schema and descriptive summaries."});
  return {rows:rows.length,columns:headers.length,profiles,quality,metrics,charts,insights,domain:roleSums.spend!==undefined&&(roleSums.clicks!==undefined||roleSums.impressions!==undefined||roleSums.conversions!==undefined)?"Marketing overview":"Dataset overview"};
}
