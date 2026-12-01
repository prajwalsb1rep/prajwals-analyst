export const LIMITS={"bytes":100000000,"rows":500000,"columns":200,"cells":10000000,"field":1000000,"header":1000000};
export class CsvParser{
  constructor(limits=LIMITS){this.limits=limits;this.headers=null;this.rows=[];this.row=[];this.field="";this.state="plain";this.skipLF=false;this.delimiter=null;this.prefix="";this.headerQuoted=false;this.counts=[0,0,0];this.nonBlank=false;this.started=false;}
  put(c){if(this.field.length>=this.limits.field)throw Error("A CSV field exceeds the safe 1-million-character limit.");this.field+=c}
  push(){this.row.push(this.field);this.field="";this.state="plain";if(this.row.length>this.limits.columns)throw Error("CSV exceeds the supported column limit.")}
  finishRow(){
    this.push();const row=this.row;this.row=[];
    if(row.every(x=>!x.trim()))return;
    if(!this.headers){this.headers=row.map(x=>x.trim());if(this.headers.some(x=>!x)||new Set(this.headers.map(x=>x.toLowerCase())).size!==this.headers.length)throw Error("Column names must be nonempty and unique.");return}
    if(row.length!==this.headers.length)throw Error("CSV row "+(this.rows.length+2)+" has "+row.length+" fields; expected "+this.headers.length+". Check delimiters and quotes.");
    if(this.rows.length>=this.limits.rows||(this.rows.length+1)*this.headers.length>this.limits.cells)throw Error("This CSV exceeds the safe structural limit (500,000 rows or 10 million cells). Export fewer rows or columns.");
    this.rows.push(row);
  }
  parse(text){
    for(let i=0;i<text.length;i++){
      let c=text[i];
      if(this.skipLF){this.skipLF=false;if(c==="\n")continue;}
      if(this.state==="quoted"){if(c==='"')this.state="quote";else this.put(c);continue}
      if(this.state==="quote"&&c==='"'){this.put('"');this.state="quoted";continue}
      if(c===this.delimiter){this.push();continue}
      if(c==="\n"||c==="\r"){this.finishRow();if(c==="\r")this.skipLF=true;continue}
      if(this.state==="quote"||this.state==="closed"){if(c===" "||c==="\t"){this.state="closed";continue}throw Error("Invalid character after quoted CSV field.")}
      if(c==='"'){if(this.field!=="")throw Error("Unexpected quote in an unquoted CSV field.");this.state="quoted";continue}
      this.put(c);
    }
  }
  choose(){const max=Math.max(...this.counts);this.delimiter=[",",";","\t"][this.counts.indexOf(max)];const s=this.prefix;this.prefix="";this.parse(s);}
  feed(text){
    if(!text)return;
    if(!this.started){this.started=true;text=text.replace(/^\uFEFF/,"")}
    if(text.includes("\u0000"))throw Error("The file contains null characters. Save it as UTF-8 CSV.");
    if(this.delimiter){this.parse(text);return}
    for(let i=0;i<text.length;i++){
      const c=text[i];if(this.prefix.length>=this.limits.header)throw Error("CSV header exceeds the safe length limit.");
      this.prefix+=c;
      if(c==='"'){this.headerQuoted=!this.headerQuoted;this.nonBlank=true}
      else if(!this.headerQuoted){
        const k=[",",";","\t"].indexOf(c);if(k>=0){this.counts[k]++;this.nonBlank=true}
        else if(c==="\n"||c==="\r"){if(this.nonBlank){this.choose();this.parse(text.slice(i+1));return}else{this.prefix="";this.counts=[0,0,0]}}
        else if(c.trim())this.nonBlank=true;
      }
    }
  }
  end(){
    if(!this.delimiter)this.choose();
    if(this.state==="quoted")throw Error("A quoted CSV field is not closed.");
    if(this.row.length||this.field||this.state!=="plain")this.finishRow();
    if(!this.headers||!this.rows.length)throw Error("No data rows found. Upload a CSV with a header and data.");
    return {headers:this.headers,rows:this.rows};
  }
}
export function parseCsv(csv){if(typeof csv!=="string"||!csv.length)throw Error("The file is empty.");if(csv.length>LIMITS.bytes)throw Error("CSV exceeds 100 MB.");const p=new CsvParser();p.feed(csv);return p.end()}
export async function parseBlob(blob,progress=()=>{}){
  if(!blob||typeof blob.stream!=="function"||!Number.isFinite(blob.size)||blob.size<=0||blob.size>LIMITS.bytes)throw Error("Choose a nonempty CSV up to 100 MB.");
  const p=new CsvParser(),decoder=new TextDecoder("utf-8",{fatal:true}),reader=blob.stream().getReader();let read=0,last=-1;
  try{for(;;){const {done,value}=await reader.read();if(done)break;read+=value.byteLength;if(read>LIMITS.bytes)throw Error("CSV exceeds 100 MB.");p.feed(decoder.decode(value,{stream:true}));const percent=Math.floor(read/blob.size*100);if(percent!==last){last=percent;progress(percent)}}p.feed(decoder.decode());return p.end()}
  catch(e){try{await reader.cancel()}catch{}if(e instanceof TypeError)throw Error("CSV could not be decoded as UTF-8. Re-export the file as UTF-8 CSV.");throw e}finally{reader.releaseLock()}
}
