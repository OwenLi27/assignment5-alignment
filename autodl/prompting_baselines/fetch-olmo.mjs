import fs from 'node:fs/promises';
import {createReadStream,createWriteStream} from 'node:fs';
import {pipeline} from 'node:stream/promises';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
const exec=promisify(execFile);
const root='/root/autodl-tmp/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B';
const tmp='/root/autodl-tmp/.olmo-transfer';
const snapshot=root+'/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf';
const step=16*1024*1024;
await fs.mkdir(tmp,{recursive:true});
const files=[['model-00001-of-00002.safetensors',4983360992,'c52e4ac8bf4867e698d908f9e8c2b84aa891b91dff066d46bf2a7cf453ad77fb'],['model-00002-of-00002.safetensors',956326560,'5f80762572fe28aca49b01b98895d96ca529b9792fc10925a977a161ad768d30']];
for(const [file,size,hash] of files){
 const blob=root+'/blobs/'+hash, partial=blob+'.incomplete';
 if(!(await fs.stat(blob).catch(()=>null))){
 let offset=(await fs.stat(partial).catch(()=>null))?.size??0;
 for(let attempt=0;attempt<2;attempt++){
 const parts=[];for(let i=offset;i<size;i+=step) parts.push(i);
 const queue=parts.slice();
 async function worker(){
 while(queue.length){
 const start=queue.shift(),end=Math.min(start+step,size)-1;
 const part=tmp+'/'+hash+'-'+start;
 if((await fs.stat(part).catch(()=>null))?.size===end-start+1)continue;
 const url='https://modelscope.cn/models/allenai/OLMo-2-0425-1B/resolve/master/'+file+'?part='+start;
 await exec('curl',['-fsSL','--retry','4','--retry-all-errors','--connect-timeout','12','--max-time','120','--range',start+'-'+end,'--max-filesize',String(end-start+1),'-D',part+'.hdr','-o',part+'.tmp',url]);
 const headers=(await fs.readFile(part+'.hdr','utf8')).toLowerCase();
 if(!headers.includes('content-range: bytes '+start+'-'+end+'/'+size)||(await fs.stat(part+'.tmp')).size!==end-start+1)throw Error('Invalid range '+start);
 await fs.rename(part+'.tmp',part);
 }}
 await Promise.all(Array.from({length:10},worker));
 const chunks=[...(offset?[partial]:[]),...parts.map(i=>tmp+'/'+hash+'-'+i)];
 const out=tmp+'/'+hash+'.verified';
 const h=createHash('sha256');
 async function* assemble(){for(const src of chunks)for await(const data of createReadStream(src)){h.update(data);yield data;}}
 await pipeline(assemble(),createWriteStream(out));
 if(h.digest('hex')===hash){await fs.rename(out,blob);console.log('SHA256 verified',file);break;}
 if(!offset||attempt)throw Error('SHA256 mismatch '+file);
 console.log('Cached prefix mismatch, fetching clean copy');offset=0;
 }}
 await fs.symlink('../../blobs/'+hash,snapshot+'/'+file).catch(e=>{if(e.code!=='EEXIST')throw e;});
}
console.log('Both shards ready');
