export function cleanRows(headers,rows){
  const norm=s=>s.toLowerCase().replace(/[^a-z0-9]+/g," ").trim();
  let trimmed=0,normalizedMissing=0,duplicateRows=0;
  // Mutate only parser-owned cells; never mutate the source file.
  const sourceRows=rows.length,unique=[],buckets=new Map();
  const equal=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i]);
  for(const row of rows){
    let hash=2166136261;
    for(let j=0;j<row.length;j++){
      const v=row[j],s=v.trim();if(s!==v)trimmed++;if(/^(?:null|n\/a|nan)$/i.test(s)){normalizedMissing++;row[j]=""}else row[j]=s;
      for(let k=0;k<row[j].length;k++)hash=Math.imul(hash^row[j].charCodeAt(k),16777619);
      hash=Math.imul(hash^0xffff,16777619);
    }
    // Hash is only an index; exact equality is required, even on collision.
    const hit=buckets.get(hash);
    if(hit===undefined){buckets.set(hash,row);unique.push(row)}
    else if(Array.isArray(hit[0])){if(hit.some(r=>equal(r,row)))duplicateRows++;else{hit.push(row);unique.push(row)}}
    else if(equal(hit,row))duplicateRows++;
    else{buckets.set(hash,[hit,row]);unique.push(row)}
  }
  const id=headers.findIndex(h=>/^(order id|orderid|transaction id|transactionid)$/.test(norm(h)));
  let removed=0,output=rows;
  if(duplicateRows&&id>=0){
    const ids=new Set();let valid=true;
    for(const row of unique){if(!row[id]||/^(na|n\/a|null|nan)$/i.test(row[id])||ids.has(row[id])){valid=false;break}ids.add(row[id]);}
    if(valid){output=unique;removed=duplicateRows}
  }
  return {rows:output,log:{sourceRows,trimmed,normalizedMissing,duplicateRows,removed,retainedDuplicates:duplicateRows-removed}};
}
export function commerce(headers,rows,profiles,cleaning,numeric,date){
  const norm=s=>s.toLowerCase().replace(/[^a-z0-9]+/g," ").trim();
  const lookup=(...aliases)=>{const matches=profiles.filter(p=>aliases.includes(norm(p.name)));return matches.length===1?matches[0].i:-1};
  const o=lookup("order id","orderid"), customer=lookup("customer id","customerid"), revenue=lookup("revenue","net revenue","sales revenue","net sales"), status=lookup("order status","fulfillment status"), profit=lookup("contribution profit","contribution margin amount"), gross=lookup("gross sales","gross revenue"), discount=lookup("discount","discount amount"), refund=lookup("refund","refund amount"),currency=lookup("currency","currency code"),dateCol=lookup("date","order date","transaction date"),cogs=lookup("cogs","cost of goods sold"),ship=lookup("shipping cost"),fee=lookup("payment fee"),days=lookup("delivery days"),rating=lookup("rating","customer rating");
  if(o<0||revenue<0)return null;
  const ids=new Set(rows.map(r=>r[o]));if(ids.has("")||ids.has("na")||ids.size!==rows.length)return null;
  const complete=i=>i>=0&&rows.every(r=>numeric(r[i])!==null);
  const sum=(data,i)=>i<0?null:data.reduce((a,r)=>a+numeric(r[i]),0);
  const currencySet=currency>=0?new Set(rows.map(r=>r[currency].toUpperCase())):new Set();
  const code=currencySet.size===1?[...currencySet][0]:null;
  const unit=code&&/^[A-Z]{3}$/.test(code)?code:null;
  const comparable=currency<0||unit!==null;
  const validRev=complete(revenue)&&comparable;
  const rev=validRev?sum(rows,revenue):null;
  const validProfit=complete(profit)&&comparable;
  const cp=validProfit?sum(rows,profit):null;
  const fmt=n=>new Intl.NumberFormat(unit==="INR"?"en-IN":"en-US",{maximumFractionDigits:2}).format(n);
  const money=n=>unit?unit+" "+fmt(n):fmt(n)+" (unit unspecified)";
  const pct=n=>n.toFixed(1)+"%";
  const metrics=[],charts=[],insights=[];
  const metric=(label,value,format,note)=>{if(Number.isFinite(value))metrics.push({label,value,format,note,...(format==="money"?{currency:unit}: {})})};
  const finding=(title,detail,action,priority="Opportunity",visual)=>insights.push({title,detail,action,priority,...(visual?{visual}: {})});
  metric("Unique orders",ids.size,"integer","Distinct order IDs · all recorded statuses");
  if(rev!==null){metric(/^(net revenue|net sales)$/.test(norm(headers[revenue]))||complete(gross)&&complete(discount)&&complete(refund)&&rows.every(r=>Math.abs(numeric(r[gross])-numeric(r[discount])-numeric(r[refund])-numeric(r[revenue]))<=.03)?"Net revenue":"Reported revenue",rev,"money","Sum of "+headers[revenue]+" · all statuses, no additional refund subtraction");metric("Revenue per recorded order",rev/ids.size,"money","Net revenue ÷ all unique recorded orders");}
  if(cp!==null){metric("Contribution profit",cp,"money","Sum of reported "+headers[profit]+" · negative values retained");if(rev>0)metric("Contribution margin",100*cp/rev,"percent","Reported contribution profit ÷ net revenue");}
  const statusKey=r=>status<0?"":norm(r[status]);
  const delivered=status>=0?rows.filter(r=>["delivered","fulfilled","completed"].includes(statusKey(r))):[];
  if(status>=0&&delivered.length){metric("Delivered orders",delivered.length,"integer","Delivered, fulfilled or completed status");if(validRev)metric("Delivered order value",sum(delivered,revenue)/delivered.length,"money","Net revenue of delivered orders ÷ delivered orders");}
  if(customer>=0){
    const counts=new Map();let missingCustomer=0;
    for(const r of rows){if(!r[customer]||/^(na|n\/a|null|nan)$/i.test(r[customer])){missingCustomer++;continue}counts.set(r[customer],(counts.get(r[customer])||0)+1)}
    const repeat=[...counts.values()].filter(n=>n>1).length;
    if(counts.size){metric("Observed customers",counts.size,"integer","Distinct nonmissing customer IDs");metric("Repeat-order customers",100*repeat/counts.size,"percent","Customers with multiple recorded orders; all statuses, observed window only");finding("Repeat ordering and retention",fmt(repeat)+" of "+fmt(counts.size)+" identified customers ("+pct(100*repeat/counts.size)+") placed more than one recorded order. This includes all statuses and is not a cohort retention or lifetime-value estimate."+(missingCustomer?" "+fmt(missingCustomer)+" orders lack customer IDs.":""),"Compare repeat purchasing among fulfilled orders and build retention cohorts before investing in acquisition versus retention.","Opportunity",{title:"Observed customer ordering",unit:"number",items:[{label:"Repeat-order customers",value:repeat},{label:"Single-order customers",value:counts.size-repeat}]});}
  }
  if(currency>=0&&!comparable)finding("Currency consistency prevents financial totals","Currency values are mixed, missing, or ambiguous. Monetary aggregation is suppressed.","Standardize currency and convert at documented exchange rates before comparing financial performance.","Data quality");
  if(rev===null&&comparable)finding("Revenue cannot be fully reconciled","At least one revenue value is missing or invalid. Full revenue totals are suppressed.","Resolve missing or invalid values in the source export.","Data quality");
  if(rev!==null&&complete(gross)&&complete(discount)&&complete(refund)){
    const g=sum(rows,gross),d=sum(rows,discount),f=sum(rows,refund);
    const mismatch=rows.filter(r=>Math.abs(numeric(r[gross])-numeric(r[discount])-numeric(r[refund])-numeric(r[revenue]))>.03).length;
    if(g>0){metric("Discount / gross sales",100*d/g,"percent","Reported discounts ÷ gross sales");metric("Refund / gross sales",100*f/g,"percent","Reported refund amount ÷ gross sales");}
    if(!mismatch&&g>0){finding("Gross-to-net revenue leakage",money(g)+" gross sales less "+money(d)+" discounts and "+money(f)+" refunds reconciles to "+money(rev)+" net revenue. Discounts and refunds together represent "+pct((d+f)/g*100)+" of gross sales.","Compare discount and refund intensity by product and campaign; test whether promotions deliver incremental contribution profit.","Performance",{title:"Reported gross-to-net components",unit:"money",items:[{label:"Gross sales",value:g},{label:"Discounts",value:-d},{label:"Refunds",value:-f},{label:"Net revenue",value:rev}]});charts.push({kind:"bar",title:"Gross-to-net revenue bridge",subtitle:"Reported totals · "+(unit||"source units"),labels:["Gross sales","Discounts","Refunds","Net revenue"],values:[g,-d,-f,rev]});}
    else if(mismatch)finding("Gross-to-net reconciliation exception",fmt(mismatch)+" rows do not match gross sales minus discounts minus refunds within 0.03 source units.","Check tax, adjustments, and source accounting definitions before attributing revenue leakage.","Data quality");
  }
  if(rev!==null&&cp!==null&&complete(cogs)&&complete(ship)&&complete(fee)){
    const mismatches=rows.filter(r=>Math.abs(numeric(r[revenue])-numeric(r[cogs])-numeric(r[ship])-numeric(r[fee])-numeric(r[profit]))>.03).length;
    if(mismatches)finding("Contribution reconciliation exception",fmt(mismatches)+" rows do not reconcile to net revenue less the three reported cost fields.","Confirm whether other variable costs are included.","Data quality");
  }
  if(status>=0){
    const groups=new Map();for(const r of rows){const k=statusKey(r)||"(missing)";const a=groups.get(k)||{n:0,p:0};a.n++;if(validProfit)a.p+=numeric(r[profit]);groups.set(k,a);}
    const failed=[...groups].filter(([k])=>/^(returned|rto|return to origin)$/.test(k));
    const failN=failed.reduce((a,x)=>a+x[1].n,0), failProfit=failed.reduce((a,x)=>a+x[1].p,0);
    if(failN){metric("Return / RTO order rate",100*failN/rows.length,"percent","Returned + RTO statuses ÷ all recorded orders");finding("Returns and RTO are an operational cost",fmt(failN)+" returned or RTO orders represent "+pct(100*failN/rows.length)+" of recorded orders."+(validProfit?" Their combined reported contribution profit is "+money(failProfit)+".":""),"Investigate product, geography and payment-method concentrations; distinguish return-to-origin from customer-initiated returns.","Risk",{title:"Share of recorded orders",unit:"percent",items:[{label:"Returned / RTO",value:100*failN/rows.length},{label:"Other recorded statuses",value:100*(rows.length-failN)/rows.length}]});}
    const ordered=[...groups].sort((a,b)=>b[1].n-a[1].n);
    charts.push({kind:"bar",title:"Order outcome mix",subtitle:"All unique recorded orders",labels:ordered.map(x=>x[0]),values:ordered.map(x=>x[1].n)});
    if(validProfit)charts.push({kind:"bar",title:"Contribution profit by order outcome",subtitle:"Includes negative contributions · "+(unit||"source units"),labels:ordered.map(x=>x[0]),values:ordered.map(x=>x[1].p)});
    const cancel=[...groups].filter(([k])=>/^(cancelled|canceled)$/.test(k)).reduce((a,x)=>a+x[1].n,0);
    if(cancel)metric("Cancellation rate",100*cancel/rows.length,"percent","Cancelled orders ÷ all recorded orders");
  }
  const dimensions=[["Acquisition channel",lookup("acquisition channel","marketing channel")],["Product category",lookup("product category","category")],["Product",lookup("product","product name")],["Region",lookup("region")],["Payment method",lookup("payment method")],["Campaign",lookup("campaign","campaign name")]];
  for(const [label,i] of dimensions){
    if(i<0)continue;const groups=new Map();
    for(const r of rows){const k=r[i]||"(Missing)",a=groups.get(k)||{n:0,r:0,p:0,failed:0};a.n++;if(validRev)a.r+=numeric(r[revenue]);if(validProfit)a.p+=numeric(r[profit]);if(/^(returned|rto|return to origin)$/.test(statusKey(r)))a.failed++;groups.set(k,a);}
    if(groups.size<2||groups.size>5000)continue;
    const arr=[...groups],minN=Math.max(20,Math.ceil(rows.length*.005));
    if(validRev){
      const sorted=arr.slice().sort((a,b)=>b[1].r-a[1].r),top=sorted.slice(0,8);
      charts.push({kind:"bar",title:"Revenue by "+label.toLowerCase(),subtitle:"Top "+top.length+" · "+(unit||"source units"),labels:top.map(x=>x[0]),values:top.map(x=>x[1].r)});
      if(validProfit){const sortedP=arr.slice().sort((a,b)=>b[1].p-a[1].p),pTop=sortedP.slice(0,8);charts.push({kind:"bar",title:"Contribution profit by "+label.toLowerCase(),subtitle:"Top "+pTop.length+" · "+(unit||"source units"),labels:pTop.map(x=>x[0]),values:pTop.map(x=>x[1].p)});}
      const [key,a]=sorted[0];
      if(rev>0&&a.n>=minN&&a.r>=0)finding(label+" revenue concentration",key+" contributes "+money(a.r)+" ("+pct(a.r/rev*100)+" of net revenue) across "+fmt(a.n)+" orders."+(validProfit?" Reported contribution margin is "+(a.r>0?pct(a.p/a.r*100):"not defined")+".":""),"Assess concentration risk and compare contribution margins before reallocating resources.");
      if(validProfit&&rev>0){
        const eligible=arr.filter(x=>x[1].n>=minN&&x[1].r>0).sort((a,b)=>a[1].p/a[1].r-b[1].p/b[1].r);
        if(eligible.length>=2){const [k,a]=eligible[0], [k2,b]=eligible[eligible.length-1];if(b.p/b.r-a.p/a.r>=.03)finding(label+" margin gap",k+" has "+pct(100*a.p/a.r)+" reported contribution margin on "+fmt(a.n)+" orders versus "+pct(100*b.p/b.r)+" for "+k2+" ("+fmt(b.n)+" orders).","Review product mix, discounting, shipping and variable costs; this is a descriptive comparison, not proof of causation.","Performance",{title:"Reported contribution margin",unit:"percent",items:[{label:k,value:100*a.p/a.r},{label:k2,value:100*b.p/b.r}]});}
      }
    }
    if(status>=0){const eligible=arr.filter(x=>x[1].n>=minN).sort((a,b)=>b[1].failed/b[1].n-a[1].failed/a[1].n);if(eligible.length>=2){const [k,a]=eligible[0], [k2,b]=eligible[eligible.length-1];if(a.failed/a.n-b.failed/b.n>=.02)finding(label+" return-risk hotspot",k+" has "+pct(100*a.failed/a.n)+" returned/RTO orders ("+fmt(a.failed)+"/"+fmt(a.n)+") versus "+pct(100*b.failed/b.n)+" for "+k2+".","Check product mix, delivery coverage and payment behavior before targeting interventions.","Risk",{title:"Returned / RTO order rate",unit:"percent",items:[{label:k,value:100*a.failed/a.n},{label:k2,value:100*b.failed/b.n}]});}}
  }
  if(dateCol>=0&&validRev){
    const months=new Map();for(const r of rows){const d=date(r[dateCol]);if(!d)continue;const key=d.slice(0,7),a=months.get(key)||{r:0,p:0,n:0,days:new Set()};a.r+=numeric(r[revenue]);if(validProfit)a.p+=numeric(r[profit]);a.n++;a.days.add(d);months.set(key,a);}
    const sorted=[...months].sort((a,b)=>a[0].localeCompare(b[0]));
    if(sorted.length&&sorted.length<=240){
      charts.unshift({kind:"line",title:"Monthly net revenue",subtitle:"Observed calendar months · "+(unit||"source units")+" · missing dates excluded",labels:sorted.map(x=>x[0]),values:sorted.map(x=>x[1].r)});
      if(validProfit)charts.splice(1,0,{kind:"line",title:"Monthly contribution profit",subtitle:"Observed calendar months · "+(unit||"source units"),labels:sorted.map(x=>x[0]),values:sorted.map(x=>x[1].p)});
      // Only compare two consecutive months with every calendar day represented.
      const full=sorted.filter(([k,a])=>{const [y,m]=k.split("-").map(Number);return a.days.size===new Date(Date.UTC(y,m,0)).getUTCDate()});
      const a=full.at(-2),b=full.at(-1);
      if(a&&b){const idx=k=>Number(k.slice(0,4))*12+Number(k.slice(5));if(idx(b[0])-idx(a[0])===1&&a[1].r>0){const change=100*(b[1].r/a[1].r-1);finding("Latest complete-month revenue movement",b[0]+" net revenue "+money(b[1].r)+" vs "+money(a[1].r)+" in "+a[0]+" ("+(change>=0?"+":"")+pct(change)+"). Both months have records on every calendar day; missing or partial months are excluded from comparison.","Investigate volume, order value and channel/product mix to explain the movement; do not extrapolate the trend automatically.","Performance",{title:"Reported revenue by observed complete month",unit:"money",items:[{label:a[0],value:a[1].r},{label:b[0],value:b[1].r}]});}}
    }
  }
  if(days>=0&&delivered.length){const vals=delivered.map(r=>numeric(r[days])).filter(v=>v!==null&&v>=0);if(vals.length)metric("Average delivered lead time",vals.reduce((a,b)=>a+b,0)/vals.length,"number","Days · "+fmt(vals.length)+" delivered orders with valid delivery times");}
  if(rating>=0){const vals=rows.map(r=>numeric(r[rating])).filter(v=>v!==null&&v>=1&&v<=5);if(vals.length){metric("Average observed rating",vals.reduce((a,b)=>a+b,0)/vals.length,"number","1–5 scale assumed · "+fmt(vals.length)+" valid responses");finding("Rating coverage limits interpretation",pct(vals.length/rows.length*100)+" of recorded orders have a valid 1–5 rating. The reported average describes respondents only.","Review low-rated orders and response coverage before drawing conclusions about all customers.","Data quality");}}
  // Show material quantified findings first; do not claim ROAS/CAC without spend or attribution.
  const rank={Risk:0,Performance:1,Opportunity:2,"Data quality":3};
  insights.sort((a,b)=>(rank[a.priority]??9)-(rank[b.priority]??9));
  return {domain:"Commerce intelligence",metrics,charts:charts.slice(0,18),insights,assumptions:["One cleaned row per unique order ID; order grain inferred.","Financial totals use reported net revenue, not a second deduction of refunds.","Contribution profit is not net profit; acquisition spend, overhead and taxes may be absent.","Repeat ordering includes all recorded statuses and is limited to the observed dataset.","No ROAS, CAC or causal claims without matching spend and attribution evidence."],cleaning};
}
