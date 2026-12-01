import test from 'node:test';import assert from 'node:assert/strict';import {CsvParser,LIMITS,parseCsv,parseBlob} from '../src/csv.js';import {analyzeFile} from '../src/engine.js';
test('chunk boundary quotes, newline and escaped characters',()=>{const p=new CsvParser();for(const s of ['\uFEFFName,Value\r','\n"A, B",1\r','\n"C','\nD",2\r','\n"E""','F",3'])p.feed(s);const r=p.end();assert.deepEqual(r.rows,[['A, B','1'],['C\nD','2'],['E"F','3']])});
test('early structural guard',()=>{const p=new CsvParser({...LIMITS,rows:2});assert.throws(()=>p.feed('Name,Value\nA,1\nB,2\nC,3\n'))});
test('file stream and progress',async()=>{const progress=[];const r=await analyzeFile(new Blob(['Region,Revenue\nA,100\nB,200']),p=>progress.push(p));assert.equal(r.rows,2);assert.equal(progress.at(-1).phase,'analysis');assert.ok(progress.some(p=>p.percent===100))});
test('reject over 100 MB without reading',async()=>{await assert.rejects(()=>parseBlob({size:LIMITS.bytes+1,stream(){throw Error('must not read')}}),/100 MB/)});
test('reject invalid UTF-8',async()=>{await assert.rejects(()=>parseBlob(new Blob([new Uint8Array([255,254])])),/UTF-8/)});
test('single column CSV',()=>assert.equal(parseCsv('Value\n1\n2').rows.length,2));
