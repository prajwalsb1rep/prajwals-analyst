import {registry,normalize} from './metrics.js';
export function paidMedia(headers,rows,numeric,date,scoped=false){
  const c=registry(headers,rows,numeric), {resolve,indices,total,ratio,metric,money}=c;
  const spendAliases=["amount spent","total spent","ad spend","advertising spend","marketing spend","media spend","advertising cost","ad cost","cost","spend"];
  const si=resolve(spendAliases),ii=resolve(["impressions","total impressions"]);
  const link=resolve(["link clicks","outbound clicks","website clicks"]),all=resolve(["clicks","total clicks","clicks all","all clicks"]);
  const ci=link>=0?link:all;
  const campaign=resolve(["campaign name","campaign"]),campaignId=resolve(["campaign id","campaignid"]);
  const namedSpend=indices(spendAliases).some(i=>!["cost","spend"].includes(c.names[i]));
  const context=campaign>=0||campaignId>=0||ii>=0||ci>=0;
  if(!indices(spendAliases).length||!context||(!namedSpend&&ii<0&&ci<0))return null;
  const metrics=[],charts=[],insights=[],assumptions=[];
  const finding=(title,detail,action,priority="Performance",evidence={})=>insights.push({title,detail,action,priority,evidence});
  const add=(...args)=>{const m=metric(...args);if(m)metrics.push(m)};
  const fmt=n=>new Intl.NumberFormat("en-US",{maximumFractionDigits:2}).format(n);
  const pct=n=>n.toFixed(1)+"%";
  const entityLevels=[["Campaign",campaignId,campaign],["Ad set",resolve(["ad set id","adset id"]),resolve(["ad set name","adset name","ad set"])],["Ad",resolve(["ad id","creative id"]),resolve(["ad name","creative name","ad"])]];
  const dimensions=[...entityLevels.flatMap(x=>x.slice(1)).filter(i=>i>=0),...indices(["account id","account name","platform","publisher platform","placement","device","age","gender","country","region","industry","job title","seniority","job function","company size","objective","campaign objective","attribution setting","attribution window","result type","results type","conversion event","currency","account currency"])];
  const dateCols=indices(["date","day","reporting starts","reporting ends","start date","end date","date start","date end"]);
  const keyCols=[...new Set([...dimensions,...dateCols])];
  const summary=v=>/^(total|grand total|all campaigns|all ads|summary|all ad sets)$/i.test(v.trim());
  const entityCols=entityLevels.flatMap(x=>x.slice(1)).filter(i=>i>=0);
  let aggregateSafe=true;
  const breakdowns=indices(["placement","device","age","gender","country","region","industry","job title","seniority","job function","company size"]);
  const mixedBreakdown=breakdowns.some(i=>rows.some(r=>/^(all|total|grand total|summary)$/i.test(r[i]))&&rows.some(r=>r[i]&&!/^(all|total|grand total|summary)$/i.test(r[i])));
  if(mixedBreakdown){aggregateSafe=false;finding("Mixed breakdown totals","A breakdown contains both all-audience totals and detail segments. Combining them can double count.","Export one breakdown level without its summary rows.","Data quality")}
  const nonSummary=rows.filter(r=>!entityCols.some(i=>summary(r[i])));
  if(nonSummary.length!==rows.length){aggregateSafe=false;finding("Summary and detail rows coexist","Detected "+(rows.length-nonSummary.length)+" possible summary rows. Totals are withheld because summary scope cannot be established safely.","Export one reporting level without totals.","Data quality")}
  if(entityLevels.some(([,id,name])=>{const i=id>=0?id:name;return i>=0&&rows.some(r=>!r[i])&&rows.some(r=>r[i])})){aggregateSafe=false;finding("Mixed or incomplete reporting grain","Entity identifiers are missing on some records. Rows may represent different reporting levels.","Export a single campaign, ad set, or ad-level report.","Data quality")}
  if(rows.length>1&&(keyCols.length===0||new Set(rows.map(r=>JSON.stringify(keyCols.map(i=>r[i])))).size!==rows.length)){aggregateSafe=false;finding("Reporting keys are not unique","Repeated or unidentifiable reporting keys could double-count advertising data.","Include date, campaign/ad IDs and all breakdown dimensions; export a single non-overlapping report.","Data quality")}
  const start=resolve(["reporting starts","start date","date start"]),end=resolve(["reporting ends","end date","date end"]);
  if(start>=0&&end>=0){
    const scope=keyCols.filter(i=>i!==start&&i!==end), intervals=new Map();
    for(const r of rows){const a=date(r[start]),b=date(r[end]),key=JSON.stringify(scope.map(i=>r[i]));if(!a||!b||a>b){aggregateSafe=false;continue}const arr=intervals.get(key)||[];arr.push([a,b]);intervals.set(key,arr)}
    for(const arr of intervals.values()){arr.sort((a,b)=>a[0].localeCompare(b[0]));let maxEnd="";for(const [a,b] of arr){if(a<=maxEnd)aggregateSafe=false;if(b>maxEnd)maxEnd=b}}
    if(!aggregateSafe&&!insights.some(x=>x.title==="Reporting keys are not unique"))finding("Reporting intervals need validation","Overlapping or invalid reporting intervals may double-count performance.","Export non-overlapping daily reporting periods.","Data quality");
  }
  if(si<0)finding("Spend field is ambiguous","More than one possible spending column is present. Financial metrics are withheld.","Export one spend column per reporting scope.","Data quality");
  if(!c.comparable)finding("Mixed or invalid currency","Financial totals and cost ratios are withheld because currency values conflict or are missing.","Split exports by currency or convert using documented rates.","Data quality");
  const objective=resolve(["objective","campaign objective"]),attribution=resolve(["attribution setting","attribution window","attribution"]);
  const platform=resolve(["platform","publisher platform","ad platform"]);
  const homogeneous=i=>i<0||new Set(rows.map(r=>normalize(r[i]))).size===1&&rows.every(r=>!!r[i]);
  const contextSafe=[objective,attribution,platform].every(homogeneous)&&[["objective","campaign objective"],["attribution setting","attribution window","attribution"],["platform","publisher platform","ad platform"]].every(a=>indices(a).length<=1);
  const resultType=resolve(["result type","results type","conversion event","conversion type"]);
  let outcomes=[["Purchases",resolve(["purchases","website purchases","purchase conversions"])],["Leads",resolve(["leads","lead generation leads","lead form leads","on linkedin leads"])],["Conversions",resolve(["conversions","total conversions"])]].filter(x=>x[1]>=0);
  // Select the primary outcome using the report's explicit objective. Other event fields are not combined.
  const goal=objective>=0&&homogeneous(objective)?normalize(rows[0][objective]):"";
  const preferred=/^(sales|conversions sales|purchase|purchases|website sales|outcome sales)$/.test(goal)?"Purchases":/^(lead generation|leads|lead gen|outcome leads)$/.test(goal)?"Leads":null;
  if(preferred&&outcomes.some(x=>x[0]===preferred))outcomes=outcomes.filter(x=>x[0]===preferred);
  const ri=resolve(["results"]);
  if(!outcomes.length&&ri>=0&&resultType>=0&&homogeneous(resultType)){const rt=normalize(rows[0][resultType]);if(/^(lead|leads|onsite leads|on facebook leads|on linkedin leads|website leads)$/.test(rt))outcomes.push(["Leads",ri]);else if(/^(purchase|purchases|website purchases)$/.test(rt))outcomes.push(["Purchases",ri]);}
  if(!contextSafe||resultType>=0&&!homogeneous(resultType))finding("Conversion contexts differ","Objectives, platforms, attribution windows or result definitions differ or are incomplete. Blended conversion ratios and campaign efficiency comparisons are withheld.","ALTAIR analyzes comparable scopes automatically where the report supports it.","Data quality");
  if(outcomes.length>1)finding("Multiple conversion events","Lead, purchase and generic conversion columns represent distinct events. They are never added together.","Use separate event-level costs and assess downstream quality.","Data quality");
  const outcomeSafe=contextSafe&&indices(["result type","results type","conversion event","conversion type"]).length<=1&&(resultType<0||homogeneous(resultType));
  const calc=data=>{
    const s=aggregateSafe&&c.comparable?total(data,si):null,im=aggregateSafe?total(data,ii):null,cl=aggregateSafe?total(data,ci):null;
    const os=outcomeSafe&&aggregateSafe?outcomes.map(([label,i])=>[label,total(data,i),i]):[];
    return {s,im,cl,os};
  };
  const a=calc(rows), clickLabel=link>=0?"Link / outbound clicks":"Reported clicks";
  add("Reporting rows",rows.length,"integer","Cleaned rows; not unique people");
  add("Ad spend",a.s,"money","Sum of "+(headers[si]||"unresolved spend")+" · non-overlap inferred from reporting keys");
  add("Impressions",a.im,"integer","Sum of reported impressions");
  add(clickLabel,a.cl,"integer","Sum of "+(headers[ci]||"unresolved clicks"));
  add("CTR",homogeneous(platform)?ratio(a.cl,a.im,100):null,"percent","Sum("+clickLabel+") ÷ sum(impressions) × 100");
  add("CPC",homogeneous(platform)?ratio(a.s,a.cl):null,"money","Sum(spend) ÷ sum("+clickLabel+")");
  add("CPM",ratio(a.s,a.im,1000),"money","Sum(spend) ÷ sum(impressions) × 1,000");
  for(const [label,n] of a.os){add(label,n,"number","Reported "+label.toLowerCase()+" · attribution may be platform modeled");add(label==="Leads"?"CPL":label==="Purchases"?"Cost per purchase":"Cost per conversion",ratio(a.s,n),"money","Sum(spend) ÷ sum("+label.toLowerCase()+")");if(label==="Conversions"&&link<0)add("Reported conversions per click",ratio(n,a.cl,100),"percent","Event count ÷ reported clicks; not necessarily a click-through conversion rate")}
  const rv=resolve(["purchase conversion value","purchases conversion value","website purchases conversion value","purchase value","conversion value","total conversion value","attributed revenue"]);
  const attributed=aggregateSafe&&outcomeSafe&&c.comparable&&outcomes.length<=1?total(rows,rv):null;
  add("Reported conversion value",attributed,"money","Platform-reported value; may be configured, not verified revenue");
  add("Reported ROAS",ratio(attributed,a.s),"ratio","Reported conversion value ÷ spend; not verified incremental revenue");
  if(rv<0&&indices(["revenue","net revenue","gross revenue"]).length)finding("Revenue attribution not established","A revenue column is present but is not explicitly identified as attributed conversion value. ROAS is withheld.","Use an attributed purchase-value export with matching reporting scope.","Data quality");
  if(indices(["reach","frequency","unique clicks","unique impressions"]).length)finding("Unique-audience metrics are not additive","Reach, frequency and unique clicks cannot generally be summed across reporting rows.","Use platform-deduplicated reach or frequency for the exact reporting period and level.","Data quality");
  if(ri>=0&&!outcomes.length)finding("Results metric needs an event definition","The Results column has no supported, consistent event type. Cost per result is withheld.","Export result type or an explicit leads, purchases, or conversion column.","Data quality");
  if(a.s!==null&&a.s>0&&a.os.length===1&&a.os[0][1]===0)finding("Spend with no reported outcomes",money(a.s)+" spent with zero "+a.os[0][0].toLowerCase()+".","Check tracking, attribution lag and campaign objective before changing spend.","Risk",{spend:a.s,outcomes:0});
  const group=(data,i)=>{const m=new Map();for(const r of data){const k=r[i]||"(Missing)",g=m.get(k)||[];g.push(r);m.set(k,g)}return [...m]};
  for(const [label,id,name] of entityLevels){
    const i=id>=0?id:name;if(i<0||!aggregateSafe)continue;
    const groups=group(rows,i);if(groups.length<2||groups.length>5000)continue;
    const evaluated=groups.map(([k,g])=>({k:name>=0&&id>=0?(g[0][name]||k)+" ["+k+"]":k,...calc(g)}));
    if(a.s!==null){const top=evaluated.filter(x=>x.s!==null).sort((x,y)=>y.s-x.s).slice(0,10);charts.push({kind:"bar",title:label+" spend",subtitle:"Top "+top.length+" · "+(c.unit||"source units"),labels:top.map(x=>x.k),values:top.map(x=>x.s)})}
    if(a.os.length===1&&a.s>0&&a.os[0][1]>0){
      const event=a.os[0][0],eligible=evaluated.filter(x=>x.s!==null&&x.s>=a.s*.02&&x.os[0]?.[1]!==null);
      const zero=eligible.filter(x=>x.os[0][1]===0);
      if(zero.length){const z=zero.reduce((s,x)=>s+x.s,0);finding(label+" spend with zero "+event.toLowerCase(),zero.length+" "+label.toLowerCase()+" group(s) consumed "+money(z)+" ("+pct(z/a.s*100)+" of spend) without a reported outcome.","Check attribution delay, tracking and objectives; investigate before reducing budgets.","Risk",{spend:z,totalSpend:a.s,groups:zero.length})}
      const eligibleWithEvents=eligible.filter(x=>x.os[0][1]>=20&&x.s>0).sort((x,y)=>x.s/x.os[0][1]-y.s/y.os[0][1]);
      if(eligibleWithEvents.length>=2){const best=eligibleWithEvents[0],worst=eligibleWithEvents.at(-1),b=best.s/best.os[0][1],w=worst.s/worst.os[0][1];if(w/b>=1.25)finding(label+" efficiency gap",worst.k+" costs "+money(w)+" per "+event.toLowerCase()+" event versus "+money(b)+" for "+best.k+" ("+fmt(worst.os[0][1])+" vs "+fmt(best.os[0][1])+" events).","Compare audience, creative, objective and lead/order quality. Test reallocations rather than assume scalable returns.","Opportunity",{bestCost:b,worstCost:w,bestEvents:best.os[0][1],worstEvents:worst.os[0][1]});}
      const top=eligible.filter(x=>x.os[0][1]>0).sort((x,y)=>y.s-x.s).slice(0,10);
      if(top.length)charts.push({kind:"bar",title:label+" cost per "+event.toLowerCase()+" event",subtitle:"Top spend groups with reported outcomes",labels:top.map(x=>x.k),values:top.map(x=>x.s/x.os[0][1])});
      const inefficient=eligible.filter(x=>x.s>0&&x.os[0][1]>0&&x.s/a.s-x.os[0][1]/a.os[0][1]>=.1).sort((x,y)=>(y.s/a.s-y.os[0][1]/a.os[0][1])-(x.s/a.s-x.os[0][1]/a.os[0][1]))[0];
      if(inefficient)finding(label+" budget-to-outcome imbalance",inefficient.k+" accounts for "+pct(100*inefficient.s/a.s)+" of spend and "+pct(100*inefficient.os[0][1]/a.os[0][1])+" of "+event.toLowerCase()+".","Investigate efficiency and outcome quality before changing allocation.","Risk",{spendShare:inefficient.s/a.s,outcomeShare:inefficient.os[0][1]/a.os[0][1]});
    }
  }
  const day=resolve(["date","day"]);
  const daily=day>=0?day:start>=0&&end>=0&&rows.every(r=>r[start]===r[end])?start:-1;
  if(aggregateSafe&&daily>=0&&rows.every(r=>!!date(r[daily]))){
    const dailyRows=group(rows,daily).sort((x,y)=>x[0].localeCompare(y[0]));
    if(dailyRows.length<=366&&a.s!==null)charts.unshift({kind:"line",title:"Daily spend",subtitle:"Observed reporting days only",labels:dailyRows.map(x=>x[0]),values:dailyRows.map(x=>calc(x[1]).s)});
    if(dailyRows.length>=14&&a.os.length===1&&a.s!==null){
      const recent=dailyRows.slice(-14),contiguous=recent.every((x,i)=>i===0||Date.parse(date(x[0]))-Date.parse(date(recent[i-1][0]))===86400000);
      if(contiguous){const prev=calc(recent.slice(0,7).flatMap(x=>x[1])),curr=calc(recent.slice(7).flatMap(x=>x[1]));
        const p=prev.os[0]?.[1],q=curr.os[0]?.[1];
        if(p>=20&&q>=20&&prev.s>0&&curr.s>0&&prev.im>0&&curr.im>0&&prev.cl>0&&curr.cl>0){
          const before=prev.s/p,after=curr.s/q,change=(after/before-1)*100;
          const cpm=100*((curr.s/curr.im)/(prev.s/prev.im)-1),ctr=100*((curr.cl/curr.im)/(prev.cl/prev.im)-1),eventPerClick=100*((q/curr.cl)/(p/prev.cl)-1);
          if(Math.abs(change)>=10)finding("Seven-day acquisition cost movement","Cost per "+a.os[0][0].toLowerCase()+" event changed "+(change>=0?"+":"")+pct(change)+" ("+money(before)+" → "+money(after)+"). CPM "+(cpm>=0?"+":"")+pct(cpm)+", CTR "+(ctr>=0?"+":"")+pct(ctr)+", reported events per click "+(eventPerClick>=0?"+":"")+pct(eventPerClick)+". These are arithmetic drivers, not causal attribution; conversions can include view-through events.","Inspect changes in auction costs, response rates and conversion mix; verify attribution lag and tracking.","Performance",{previousCost:before,currentCost:after,cpmChange:cpm,ctrChange:ctr,eventPerClickChange:eventPerClick});
        }
      }
    }
  }
  // Within comparable, non-overlapping scopes, calculate business outcomes and funnel diagnostics.
  if(aggregateSafe&&outcomeSafe&&a.s!==null&&a.s>0&&a.os.length===1&&a.os[0][1]!==null){
    const [event,n]=a.os[0];
    const primaryCost=ratio(a.s,n);
    const campaignGroups=campaignId>=0?group(rows,campaignId):campaign>=0?group(rows,campaign):[];
    const label=event==="Leads"?"CPL":event==="Purchases"?"Cost per purchase":"Cost per conversion";
    const qualified=resolve(["qualified leads","mqls","marketing qualified leads"]);
    const lpv=resolve(["landing page views","landing page visits"]);
    const q=event==="Leads"?total(rows,qualified):null;
    if(q!==null&&n>0&&q<=n&&rows.every(r=>c.value(r,qualified)<=c.value(r,a.os[0][2]))){
      add("Qualified leads",q,"number","Reported qualified leads");
      add("Cost per qualified lead",ratio(a.s,q),"money","Sum(spend) ÷ reported qualified leads");
      const rate=q/n*100;
      finding("Lead volume versus lead quality",fmt(q)+" of "+fmt(n)+" reported leads qualify ("+pct(rate)+"). "+(q>0?"Cost per qualified lead is "+money(a.s/q)+" versus "+money(primaryCost)+" per reported lead.":"No qualified leads are reported."),"Prioritize qualified-lead cost rather than raw lead volume; verify the qualification definition.","Performance",{});
      insights.at(-1).visual={title:"Reported lead qualification",unit:"number",items:[{label:"All leads",value:n},{label:"Qualified leads",value:q}]};
      if(campaignGroups.length>=2){
        const segments=campaignGroups.map(([k,g])=>({k:campaign>=0?g[0][campaign]:k,n:total(g,a.os[0][2]),q:total(g,qualified),s:total(g,si)})).filter(x=>x.n>=20&&x.q!==null&&x.q<=x.n&&x.s>0);
        const eligible=segments.filter(x=>x.q>=10).sort((x,y)=>x.s/x.q-y.s/y.q);
        if(eligible.length>=2){const best=eligible[0],worst=eligible.at(-1);if(worst.s/worst.q>=1.25*best.s/best.q){finding("Qualified-lead cost gap",worst.k+" costs "+money(worst.s/worst.q)+" per qualified lead versus "+money(best.s/best.q)+" for "+best.k+". Both have at least 10 qualified leads.","Review lead quality and targeting before changing allocations.","Opportunity",{});insights.at(-1).visual={title:"Cost per qualified lead",unit:"money",items:[{label:best.k,value:best.s/best.q},{label:worst.k,value:worst.s/worst.q}]};}}
      }
    }
    const visits=total(rows,lpv);
    if(visits!==null&&a.cl>0&&visits<=a.cl&&rows.every(r=>c.value(r,lpv)<=c.value(r,ci))){
      add("Landing page views",visits,"number","Reported landing page views");
      const rate=visits/a.cl*100;
      if(rate<85){finding("Clicks not reflected in landing page views",fmt(a.cl-visits)+" more reported clicks than landing page views; view-to-click ratio is "+pct(rate)+". This is an event-count comparison, not a deduplicated user funnel.","Investigate page load speed, click definitions, tracking and accidental clicks.","Risk",{});insights.at(-1).visual={title:"Reported click and page-view events",unit:"number",items:[{label:"Clicks",value:a.cl},{label:"Landing page views",value:visits}]};}
    }
    if(event==="Purchases"&&attributed!==null&&primaryCost!==null){
      const refund=resolve(["refund amount","refunds"]),contribution=resolve(["contribution profit","contribution margin amount"]);
      const f=total(rows,refund),p=total(rows,contribution,{signed:true});
      if(f!==null&&attributed>0){finding("Reported refunds reduce attributed value",money(f)+" reported refunds represent "+pct(f/attributed*100)+" of reported purchase value. The report does not establish whether value already excludes refunds.","Reconcile refund accounting against orders before calculating net return.","Performance",{});insights.at(-1).visual={title:"Reported purchase value and refunds",unit:"money",items:[{label:"Purchase value",value:attributed},{label:"Refund amount",value:f}]};}
      if(p!==null){finding("Contribution versus advertising spend",money(p)+" reported contribution profit versus "+money(a.s)+" advertising spend. Whether contribution already deducts ad spend is unknown.","Verify contribution definition before estimating profit after acquisition.","Performance",{});insights.at(-1).visual={title:"Reported contribution and spend",unit:"money",items:[{label:"Contribution profit",value:p},{label:"Ad spend",value:a.s}]};}
    }
    // Objective-matched breakdowns beyond campaign hierarchy.
    for(const [label,aliases] of [["Audience",["audience segment","audience"]],["Creative format",["creative format","ad format"]],["Creative concept",["creative concept"]],["Placement",["placement"]],["Country",["country"]],["Device",["device"]],["Product line",["product line"]]]){
      const i=resolve(aliases);if(i<0)continue;
      const groups=group(rows,i).filter(([k])=>k!=="(Missing)");
      if(groups.length<2||groups.length>100)continue;
      const qualifiedGroups=groups.map(([k,g])=>({k,s:total(g,si),n:total(g,a.os[0][2])})).filter(x=>x.s!==null&&x.s>0&&x.s>=a.s*.02&&x.n!==null&&x.n>=20).sort((x,y)=>x.s/x.n-y.s/y.n);
      if(qualifiedGroups.length<2)continue;
      const lo=qualifiedGroups[0],hi=qualifiedGroups.at(-1),low=lo.s/lo.n,high=hi.s/hi.n;
      if(low>0&&high/low>=1.25){finding(label+" acquisition efficiency gap",hi.k+" costs "+money(high)+" per "+event.toLowerCase()+" event versus "+money(low)+" for "+lo.k+" ("+fmt(hi.n)+" vs "+fmt(lo.n)+" outcomes).","Investigate mix, intent and downstream quality; observed efficiency does not prove incremental return.","Opportunity",{});insights.at(-1).visual={title:label+" · "+(event==="Leads"?"cost per lead":"cost per "+event.toLowerCase()+" event"),unit:"money",items:[{label:lo.k,value:low},{label:hi.k,value:high}]};insights.at(-1).impact=hi.s;}
    }
  }
  if(!scoped)finding("Measurement boundaries","Reported events may overlap across platforms; verified customer acquisition cost, incrementality and lifetime value need compatible customer and cost data.","Use CRM, order, and acquisition-cost data with compatible identifiers and periods for those metrics.","Data quality");
  // Automatically partition incompatible contexts, keeping the global guard intact.
  const currencyFields=indices(["currency","currency code","account currency","currency of account"]);
  const scopes=[...new Set([platform,objective,attribution,resultType,...currencyFields].filter(i=>i>=0))];
  const scopesNeeded=!outcomeSafe||!c.comparable;
  if(!scoped&&aggregateSafe&&scopesNeeded&&scopes.length){
    const map=new Map();
    for(const row of rows){const vals=scopes.map(i=>row[i]);if(vals.some(v=>!v))continue;const k=JSON.stringify(vals),g=map.get(k)||[];g.push(row);map.set(k,g);}
    const scopedResults=[];
    const eligibleScopes=[...map.values()].sort((x,y)=>y.length-x.length).slice(0,32);
    for(const data of eligibleScopes){
      const result=paidMedia(headers,data,numeric,date,true);if(!result)continue;
      const name=scopes.map(i=>headers[i]+": "+data[0][i]).join(" · ");
      const currency=result.metrics.find(m=>m.format==="money"&&m.currency)?.currency||null;
      const selected=result.insights.filter(x=>x.priority!=="Data quality");
      scopedResults.push({name,rows:data.length,metrics:result.metrics,findings:selected.length});
      const ranked=selected.slice().sort((x,y)=>(y.impact||y.evidence?.spend||0)-(x.impact||x.evidence?.spend||0));
      // Preserve scope and units; interleave scopes so a large account cannot crowd out all others.
      const distinct=[];const seen=new Set();
      for(const item of ranked){const key=item.title.replace(/^(Campaign|Ad set|Ad) /,"Entity ");if(seen.has(key))continue;seen.add(key);distinct.push({...item,scope:name,currency});}
      scopedResults.at(-1).insights=distinct;
      for(const ch of result.charts.slice(0,2))charts.push({...ch,title:ch.title+" · "+name,subtitle:ch.subtitle});
    }
    for(let i=0;i<8;i++)for(const scope of scopedResults){if(scope.insights[i])insights.push(scope.insights[i]);}
    if(scopedResults.length){
      finding("Automatic comparable reporting scopes",scopedResults.length+" compatible scopes analyzed separately; "+scopedResults.reduce((n,s)=>n+s.rows,0)+" of "+rows.length+" rows covered. Blended conversion costs remain withheld.","Review scope-specific business findings in Insights.","Data quality");
      assumptions.push("Scope comparisons use matching reported platform, objective, attribution, result type and currency when present. Missing scope values are excluded; at most 32 scopes are analyzed. No cross-platform conversion deduplication.");
    }
    // Attach compact scoped KPI evidence to the result rather than mixing unlike outcome totals.
    return {domain:"Paid media intelligence",metrics,charts:charts.slice(0,24),insights:[...insights.filter(s=>s.priority!=="Data quality"),...insights.filter(s=>s.priority==="Data quality")],assumptions,scopes:scopedResults.map(({insights,...s})=>s)};
  }
  assumptions.push("Advertising context inferred from explicitly recognized spend and campaign/delivery fields. Reporting key uniqueness is a heuristic, not proof of non-overlap.","Unique audience metrics are not aggregated. Ratios use totals rather than averages of reported row ratios.","Conversion metrics require consistent known contexts when those columns are present; absent attribution settings cannot be verified.","ROAS here refers only to reported attributed conversion value, not verified revenue or profit. No automated spend changes.");
  const order={Risk:0,Opportunity:1,Performance:2,"Data quality":3};
  insights.sort((x,y)=>order[x.priority]-order[y.priority]);
  if(!charts.length)charts.push({kind:"bar",title:"Reporting coverage",subtitle:"Nonmissing values per selected field",labels:headers.slice(0,12),values:headers.slice(0,12).map((_,i)=>rows.filter(r=>!!r[i]).length)});
  return {domain:"Paid media intelligence",metrics,charts,insights,assumptions};
}
export function domainAnalysis(headers,rows,numeric){
  const c=registry(headers,rows,numeric),{resolve,total,ratio,metric}=c;
  const metrics=[],charts=[],insights=[],domains=[];
  const add=(label,v,format,note)=>{const m=metric(label,v,format,note);if(m)metrics.push(m)};
  const find=(title,detail,action,priority="Performance",visual)=>insights.push({title,detail,action,priority,...(visual?{visual}: {})});
  // Explicit compatible numerator/denominator pairs, not guessed business meaning.
  const packs=[
    {name:"Manufacturing",n:["defective units","defect count"],d:["inspected units","units inspected"],label:"Defect rate",dim:["production line","machine","machine id","plant","shift"],action:"Review process conditions and inspection consistency before changing production."},
    {name:"Operations",n:["on time deliveries","on time shipments"],d:["total deliveries","total shipments"],label:"On-time delivery rate",dim:["carrier","warehouse","region","route"],action:"Investigate carrier, route and fulfillment differences."},
    {name:"Customer support",n:["resolved tickets","tickets resolved"],d:["total tickets","tickets received"],label:"Resolution ratio",dim:["team","queue","priority","channel"],action:"Check backlog timing and resolution definitions before changing staffing."},
    {name:"Sales",n:["won deals","deals won"],d:["closed deals","deals closed"],label:"Sales win rate",dim:["sales region","sales team","sales rep","segment"],action:"Compare deal quality, pipeline mix and sales cycle before reallocating resources."}
  ];
  for(const p of packs){const ni=resolve(p.n),di=resolve(p.d);if(ni<0||di<0)continue;
    const n=total(rows,ni),d=total(rows,di);if(n===null||d===null||d<=0||rows.some(r=>c.value(r,ni)>c.value(r,di)))continue;
    // Avoid reporting known duplicate/summary keys or totals as confirmed.
    const dim=resolve(p.dim);if(dim<0||rows.some(r=>!r[dim]||/^(total|grand total|summary)$/i.test(r[dim])))continue;
    const dateI=resolve(["date","day","month","period","reporting date"]);
    const keys=new Set(rows.map(r=>JSON.stringify([r[dim],dateI<0?"":r[dateI]])));if(keys.size!==rows.length)continue;
    domains.push(p.name);add(p.label,ratio(n,d,100),"percent","Sum("+headers[ni]+") ÷ sum("+headers[di]+") × 100 · inferred comparable rows");
    const groups=new Map();for(const r of rows){const k=r[dim],a=groups.get(k)||[0,0];a[0]+=c.value(r,ni);a[1]+=c.value(r,di);groups.set(k,a)}
    const eligible=[...groups].filter(x=>x[1][1]>=20).sort((a,b)=>a[1][0]/a[1][1]-b[1][0]/b[1][1]);
    if(eligible.length){const top=eligible.slice(0,12);charts.push({kind:"bar",title:p.label+" by "+headers[dim],subtitle:"Groups with ≥20 denominator units · inferred comparable scope",labels:top.map(x=>x[0]),values:top.map(x=>100*x[1][0]/x[1][1])})}
    if(eligible.length>=2){const lo=eligible[0],hi=eligible.at(-1);find(p.label+" varies by "+headers[dim],lo[0]+" records "+(100*lo[1][0]/lo[1][1]).toFixed(1)+"% ("+lo[1][0]+"/"+lo[1][1]+") versus "+(100*hi[1][0]/hi[1][1]).toFixed(1)+"% ("+hi[1][0]+"/"+hi[1][1]+") for "+hi[0]+".",p.action,"Performance",{title:p.label,unit:"percent",items:[{label:lo[0],value:100*lo[1][0]/lo[1][1]},{label:hi[0],value:100*hi[1][0]/hi[1][1]}]})}
  }
  if(!domains.length)return null;
  if(!insights.length)find("Metric computed from eligible fields","A recognized numerator and denominator support weighted metrics. More comparable groups are needed for diagnostic comparisons.","Inspect the source definitions and reporting scope.","Data quality");
  if(!charts.length)charts.push({kind:"bar",title:"Eligible business rates",subtitle:"Weighted ratios in percent",labels:metrics.map(m=>m.label),values:metrics.map(m=>m.value)});
  return {domain:domains.join(" + ")+" intelligence",metrics,charts,insights,assumptions:["Metric eligibility is based on explicit column semantics and valid numerator/denominator pairs.","Unique dimension-period keys are required; source grain and comparability are inferred, not proven.","No causal claims or unsupported cross-sector metrics."]};
}
