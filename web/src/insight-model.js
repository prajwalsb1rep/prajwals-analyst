export function insightVisual(s){
  const e=s.evidence||{},finite=Number.isFinite;
  const bars=(title,items,unit="number")=>items.length>0&&items.every(x=>finite(x.value))?{title,items,unit}:null;
  if(s.visual){
    const v=s.visual;
    if(typeof v.title==="string"&&Array.isArray(v.items)&&v.items.length>0&&v.items.length<=6&&v.items.every(x=>typeof x.label==="string"&&finite(x.value))&&["number","percent","money","percentChange"].includes(v.unit))return v;
  }
  if(finite(e.spendShare)&&finite(e.outcomeShare)&&e.spendShare>=0&&e.spendShare<=1&&e.outcomeShare>=0&&e.outcomeShare<=1)return bars("Share of total",[ {label:"Spend share",value:e.spendShare*100},{label:"Outcome share",value:e.outcomeShare*100}],"percent");
  if(finite(e.bestCost)&&finite(e.worstCost)&&e.bestCost>=0&&e.worstCost>=0)return bars("Cost per reported event",[{label:"Lowest eligible cost",value:e.bestCost},{label:"Highest eligible cost",value:e.worstCost}],"money");
  if(finite(e.previousCost)&&finite(e.currentCost)&&e.previousCost>=0&&e.currentCost>=0)return bars("Cost per event · seven-day periods",[{label:"Previous 7 days",value:e.previousCost},{label:"Latest 7 days",value:e.currentCost}],"money");
  if(finite(e.spend)&&finite(e.totalSpend)&&e.totalSpend>0&&e.spend>=0&&e.spend<=e.totalSpend)return bars("Share of spend without reported outcomes",[{label:"Zero-outcome groups",value:e.spend/e.totalSpend*100},{label:"Other groups",value:(e.totalSpend-e.spend)/e.totalSpend*100}],"percent");
  if(finite(e.spend)&&e.spend>=0&&e.outcomes===0)return {title:"Spend without reported outcomes",items:[{label:"Spend",value:e.spend}],unit:"money"};
  return null;
}
export function insightGroups(insights){
  const categories=["Risk","Opportunity","Performance","Data quality","Observation"];
  const group=s=>categories.includes(s.priority)?s.priority:"Observation";
  const items=insights.map((s,index)=>({...s,index,group:group(s),visual:insightVisual(s)}));
  return {items,counts:categories.map(label=>({label,count:items.filter(s=>s.group===label).length})).filter(x=>x.count>0)};
}
