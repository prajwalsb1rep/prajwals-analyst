import React,{useEffect,useRef,useState} from 'react';
import * as echarts from 'echarts/core';
import {BarChart,LineChart,ScatterChart} from 'echarts/charts';
import {GridComponent,TooltipComponent} from 'echarts/components';
import {CanvasRenderer} from 'echarts/renderers';
import {Icon} from './Icon';
echarts.use([BarChart,LineChart,ScatterChart,GridComponent,TooltipComponent,CanvasRenderer]);
const short=(n:number)=>new Intl.NumberFormat(undefined,{notation:'compact',maximumFractionDigits:1}).format(n);
export default function Plot({chart,light}:{chart:any,light:boolean}){
 const node=useRef<HTMLDivElement>(null),[expanded,setExpanded]=useState(false),[allData,setAllData]=useState(false);
 useEffect(()=>{if(!node.current)return;const instance=echarts.init(node.current);const scatter=chart.kind==='scatter',bar=chart.kind==='bar',horizontal=bar&&chart.labels.some((s:any)=>String(s).length>16)&&chart.labels.length<=15,theme=getComputedStyle(node.current),fg=theme.getPropertyValue('--muted').trim(),grid=theme.getPropertyValue('--chart-grid').trim(),accent=theme.getPropertyValue('--chart').trim(),tip=theme.getPropertyValue('--chart-tooltip').trim(),ink=theme.getPropertyValue('--ink').trim();
 const axis={axisLabel:{color:fg,fontSize:11},axisLine:{lineStyle:{color:grid}},axisTick:{show:false}};
 const cat={...axis,type:'category',data:chart.labels,axisLabel:{...axis.axisLabel,rotate:horizontal?0:chart.labels?.length>7?25:0,width:horizontal?132:100,overflow:'truncate'},inverse:horizontal};
 const val={...axis,type:'value',axisLabel:{...axis.axisLabel,formatter:short},splitLine:{lineStyle:{color:grid,type:'dashed'}}};
 const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
 instance.setOption({animation:!reduced,animationDuration:400,color:[accent],tooltip:{trigger:scatter?'item':'axis',renderMode:'richText',backgroundColor:tip,borderColor:grid,textStyle:{color:ink,fontSize:12}},grid:{left:12,right:24,top:35,bottom:horizontal?15:55,containLabel:true},xAxis:scatter?{...val,name:chart.xName,nameLocation:'middle',nameGap:30}:horizontal?val:cat,yAxis:scatter?{...val,name:chart.yName,nameTextStyle:{color:fg}}:horizontal?cat:val,series:[{type:chart.kind,data:scatter?chart.points:chart.values,barMaxWidth:30,symbolSize:scatter?5:6,showSymbol:chart.labels?.length<25,smooth:false,itemStyle:{borderRadius:horizontal?[0,4,4,0]:bar?[4,4,0,0]:0,opacity:scatter ? .6 : 1},lineStyle:{width:2.3},areaStyle:chart.kind==='line'?{color:new echarts.graphic.LinearGradient(0,0,0,1,[{offset:0,color:accent+'55'},{offset:1,color:accent+'00'}])}:undefined}]});
 const ro=new ResizeObserver(()=>instance.resize());ro.observe(node.current);return()=>{ro.disconnect();instance.dispose()}},[chart,light,expanded]);
 const records=chart.kind==='scatter'?chart.points:chart.labels.map((x:any,i:number)=>[x,chart.values[i]]);
 return <article className={'panel chart '+(expanded?'chart-expanded':'')}><div className="chart-head"><div><h3>{chart.title}</h3><p>{chart.subtitle}</p></div><button className="icon-button" title={expanded?'Reduce chart':'Expand chart'} aria-label={expanded?'Reduce chart':'Expand chart'} aria-pressed={expanded} onClick={()=>setExpanded(!expanded)}><Icon name={expanded?'close':'expand'} size={16}/></button></div><div className="plot" ref={node} role="img" aria-label={chart.title}/><details><summary>View chart data</summary><div className="table-wrap"><table><thead><tr><th>{chart.xName||'Category'}</th><th>{chart.yName||'Value'}</th></tr></thead><tbody>{records.slice(0,allData?records.length:240).map((r:any,i:number)=><tr key={i}><td>{String(r[0])}</td><td>{String(r[1])}</td></tr>)}</tbody></table></div>{records.length>240&&<button className="text-button" onClick={()=>setAllData(!allData)}>{allData?'Show fewer rows':'Show all '+records.length+' rows'}</button>}</details></article>
}
