import {createServer} from 'node:http';
import {Agent,setGlobalDispatcher} from 'undici';
import {closeSync,writeSync} from 'node:fs';
import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {Episode} from './bridge/episode.ts';
import {Robot} from './robot/control.ts';
import {OperationBackend} from './operations/backend.ts';
import {agentRuntime} from './bridge/agent-runtime.ts';
import {runAgent} from './agent/host.ts';

const root=fileURLToPath(new URL('../',import.meta.url));
if(!process.env.EVO_CONFIG)throw new Error('EVO_CONFIG must name a runtime JSON file');
const config=JSON.parse(await readFile(path.resolve(root,process.env.EVO_CONFIG),'utf8'));
for(const key of ['policyPython','sandboxConfig','outputRoot'])config[key]=path.resolve(root,config[key]);
if(!process.env.OPENAI_BASE_URL||!process.env.OPENAI_API_KEY)throw new Error('OPENAI_BASE_URL and OPENAI_API_KEY are required');
if(config.jev&&!process.env.JEV_API_KEY)throw new Error('JEV_API_KEY is required when Jev is enabled');
const apiWaitMs=(config.apiRequestSeconds+30)*1000;
setGlobalDispatcher(new Agent({headersTimeout:apiWaitMs,bodyTimeout:apiWaitMs}));
let resetReady=false;
let entry:{episode:Episode,agent:Promise<void>,nativeEnded:boolean}|undefined;
async function waitForAgent() {
 let timer:ReturnType<typeof setTimeout>|undefined;
 try {await Promise.race([entry?.agent,new Promise((_,reject)=>{timer=setTimeout(()=>reject(new Error('Agent cleanup exceeded 10 seconds')),10000);})]);}
 finally {clearTimeout(timer);}
}
async function observe(data:any) {
 if(data.env_idx!==0)throw new Error('The policy bridge accepts one environment');
 if(!resetReady)throw new Error('Reset the policy before sending observations');
 if(entry?.nativeEnded)throw new Error('Reset the policy before starting another episode');
 if(!entry){
  const episode=new Episode(path.join(config.outputRoot,'episodes',randomUUID()));
  await mkdir(episode.directory,{recursive:true});
  await episode.update(data);
  const agent=(async()=>{
   const backend=new OperationBackend(episode,root,config.policyPython,`http://127.0.0.1:${config.ports.perception}`,config.cpu.ptc_threads);
   try {
    await backend.initialize();
    await runAgent(new Robot(episode,backend),root,agentRuntime(config));
   } finally {await backend.close();}
  })().catch(async error=>{
   episode.finish('runtime','host_error');await writeFile(path.join(episode.directory,'host_error.txt'),String(error.stack??error));
  });
  entry={episode,agent,nativeEnded:false};
 } else await entry.episode.update(data);
}
const server=createServer(async(req,res)=>{
 res.setHeader('connection','close');
 try {
  let body='';for await(const chunk of req)body+=chunk;
  const data=body?JSON.parse(body):{};let result:any={ok:true};
  if(req.url==='/reset') {
   if(entry&&!entry.nativeEnded)throw new Error('The previous episode has not ended');
   await waitForAgent();entry=undefined;resetReady=true;
  } else if(req.url==='/observation')await observe(data);
  else if(req.url==='/action')result=await entry!.episode.take();
  else if(req.url==='/end'){
   const {episode}=entry!;
   if(data.final_observation){await episode.update(data.final_observation);delete data.final_observation;}
   episode.finish('official','native_episode_end');
   await writeFile(path.join(episode.directory,'native_result.json'),JSON.stringify({...data,termination:episode.termination,native_actions:episode.actions}));entry!.nativeEnded=true;
   await waitForAgent();
  } else if(req.url!=='/health')throw new Error('Unknown route');
  res.writeHead(200,{'content-type':'application/json'});res.end(JSON.stringify(result));
 }catch(error){res.writeHead(500,{'content-type':'application/json'});res.end(JSON.stringify({error:String(error)}));}
});
const readyFd=process.env.EVO_BRIDGE_READY_FD;
server.listen(readyFd===undefined?config.ports.bridge:0,'127.0.0.1',()=>{
 if(readyFd===undefined)return;
 const fd=Number(readyFd);
 const address=server.address();
 if(!address||typeof address==='string')throw new Error('Bridge has no TCP port');
 writeSync(fd,String(address.port)+'\n');
 closeSync(fd);
});
for(const signal of ['SIGTERM','SIGINT'] as const)process.once(signal,()=>{
 entry?.episode.finish('runtime',signal);server.close();server.closeAllConnections();
 void waitForAgent().then(()=>process.exit(0),error=>{process.stderr.write(String(error)+'\n');process.exit(1);});
});
