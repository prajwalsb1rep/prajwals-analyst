import {analyze,analyzeFile} from './engine.js';
self.onmessage=async ({data})=>{try{const result=typeof data==='string'?analyze(data):await analyzeFile(data,progress=>self.postMessage({progress}));self.postMessage({result})}catch(error){self.postMessage({error:error.message||'Analysis failed.'})}};
