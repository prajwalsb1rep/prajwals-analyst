export function normalize(s){return String(s??"").toLowerCase().replace(/[^a-z0-9]+/g," ").trim()}
export function registry(headers,rows,numeric){
  const currencySuffix=/\s*\((USD|INR|EUR|GBP|AUD|CAD|SGD|JPY|AED|BRL|NZD|CHF|ZAR|HKD|SEK|NOK|DKK|PLN|MXN|IDR|MYR|PHP|THB|KRW)\)\s*$/i;
  const names=headers.map(h=>normalize(h.replace(currencySuffix,"")));
  const resolve=(aliases)=>{const found=names.map((n,i)=>aliases.includes(n)?i:-1).filter(i=>i>=0);return found.length===1?found[0]:-1};
  const indices=aliases=>names.map((n,i)=>aliases.includes(n)?i:-1).filter(i=>i>=0);
  const currencyIndex=resolve(["currency","currency code","account currency","currency of account"]);
  const currencies=new Set();
  const currencyFields=indices(["currency","currency code","account currency","currency of account"]);
  for(const i of currencyFields)for(const r of rows)currencies.add(r[i].trim().toUpperCase());
  const moneyHeaders=headers.filter((h,i)=>/(spend|spent|cost|revenue|conversion value|sales|profit|budget|expense|amount)/.test(names[i]));
  for(const h of moneyHeaders){const m=h.match(currencySuffix);if(m)currencies.add(m[1].toUpperCase())}
  const unit=currencies.size===1&&/^[A-Z]{3}$/.test([...currencies][0])?[...currencies][0]:null;
  const comparable=currencies.size===0||unit!==null;
  const money=n=> (unit?unit+" ":"")+new Intl.NumberFormat(unit==="INR"?"en-IN":"en-US",{maximumFractionDigits:2}).format(n)+(unit?"":" (source units)");
  const value=(r,i)=>{if(i<0)return null;let s=r[i].trim();if(unit){const symbol={INR:"₹",USD:"$",GBP:"£",EUR:"€"}[unit];if(symbol&&s.startsWith(symbol))s=s.slice(symbol.length).trim();if(s.toUpperCase().startsWith(unit+" "))s=s.slice(4).trim()}return numeric(s)};
  const total=(data,i,{signed=false}={})=>{if(i<0||!data.length)return null;let n=0;for(const r of data){const v=value(r,i);if(v===null||!Number.isFinite(v)||(!signed&&v<0))return null;n+=v}return Number.isFinite(n)?n:null};
  const ratio=(a,b,scale=1)=>a!==null&&b!==null&&b>0&&Number.isFinite(a/b*scale)?a/b*scale:null;
  const metric=(label,v,format,note)=>v!==null&&Number.isFinite(v)?{label,value:v,format,note,...(format==="money"?{currency:unit}:{})}:null;
  return {resolve,indices,names,unit,comparable,currencyIndex,value,total,ratio,metric,money};
}
