import test from 'node:test';import assert from 'node:assert/strict';import {analyze} from '../src/engine.js';
const header='Date,Platform,Campaign Name,Objective,Attribution Setting,Currency,Amount Spent,Impressions,Link Clicks,Leads,Qualified Leads,Purchases,Purchase Conversion Value,Landing Page Views,Audience Segment';
const rows=[
'2026-06-01,Meta,A,Sales,7-day click,INR,1000,10000,300,15,10,100,10000,200,Broad',
'2026-06-01,Meta,B,Sales,7-day click,INR,3000,10000,300,15,10,100,10000,200,Retargeting',
'2026-06-01,LinkedIn,C,Lead generation,30-day click,INR,2000,10000,200,100,50,0,0,150,Broad',
'2026-06-01,LinkedIn,D,Lead generation,30-day click,INR,4000,10000,200,100,20,0,0,150,Retargeting'
];
const result=()=>analyze([header,...rows].join('\n'));
const get=(s,l)=>s.metrics.find(m=>m.label===l)?.value;
test('mixed platforms automatically receive separate objective matched analysis',()=>{const r=result();assert.equal(r.scopes.length,2);const meta=r.scopes.find(s=>s.name.includes('Meta')),li=r.scopes.find(s=>s.name.includes('LinkedIn'));assert.equal(get(meta,'Cost per purchase'),20);assert.equal(get(li,'CPL'),30);assert.ok(Math.abs(get(li,'Cost per qualified lead')-6000/70)<1e-9);assert.equal(get(r,'CPL'),undefined);assert.ok(r.insights.some(s=>s.scope?.includes('Meta')&&s.priority==='Opportunity'));assert.ok(r.insights.some(s=>s.scope?.includes('LinkedIn')&&s.title==='Lead volume versus lead quality'));});
test('report duplicates still block scope aggregation',()=>{const r=analyze([header,...rows,rows[0]].join('\n'));assert.equal(r.scopes,undefined);assert.equal(get(r,'Ad spend'),undefined)});
test('mixed scopes emit visual evidence and preserve currency',()=>{const r=result();const s=r.insights.find(s=>s.scope&&s.visual?.unit==='money');assert.ok(s);assert.equal(s.currency,'INR');assert.ok(s.visual.items.every(x=>Number.isFinite(x.value)))});
test('missing or incompatible scopes never produce blended conversion costs',()=>{const r=analyze([header,...rows.map((r,i)=>i===0?r.replace('7-day click',''):r)].join('\n'));assert.equal(get(r,'Cost per purchase'),undefined);assert.ok(r.scopes.every(s=>!s.name.includes('Attribution Setting:  ·')))});
