import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import { Context } from '@deepseek-ai/cordis';
import Agent from '@deepseek-ai/dsh-agent';
import Loop from '@deepseek-ai/dsh-agent-loop';
import Llm,{createUserMessage} from '@deepseek-ai/dsh-llm';
import * as Pi from '@deepseek-ai/dsh-llm-pi-ai';
import Tools from '../tools/consultation.mjs';
import Sessions from '@deepseek-ai/dsh-session';
import Projections from '@deepseek-ai/dsh-session-projection';
import Prompt from '@deepseek-ai/dsh-system-prompt';
import Fs from '@deepseek-ai/dsh-fs-local';
import WorkingDirectory from '@deepseek-ai/dsh-working-directory';
import Attachments from '../runtime/attachments.ts';
import * as Persistence from '@deepseek-ai/dsh-session-persistence-jsonl';
import Python from '../../packages/ptc-runtime-python/index.ts';
import { mkdir,writeFile,rename } from 'node:fs/promises';
import path from 'node:path';
import { Robot } from '../robot/control.ts';
import {systemPrompt} from './system-prompt.ts';
import type {AgentRuntime} from '../runtime/agent.ts';
import {TransitionStore} from './transitions.ts';
import {EpisodeEvidence} from '../episode/evidence.ts';
import {CapabilityExecution} from '../episode/execution.ts';
import {AstraPresentation} from './presentation.ts';
import {ObservationCoordinator} from './observation.ts';
import {registerRobotCapabilities} from '../capabilities/robot-tools.ts';
import {registerDecisionTools} from './decision-tools.ts';

export async function runAgent(robot:Robot,root:string,config:AgentRuntime) {
 const episode=robot.episode;const workspace=path.join(episode.directory,'workspace');await mkdir(workspace,{recursive:true});
 const evidence=new EpisodeEvidence(robot);
 const transitions=new TransitionStore(evidence);
 const python=config.policyPython;
 const {stdout:apiReference}=await promisify(execFile)(python,[path.join(root,'packages/ptc-runtime-python/robot_api.py'),'--describe'],{timeout:10000,maxBuffer:1048576});
 const ctx=new Context();let failure:any=null,requests=0,cells=0,nudges=0;
 let recoveryNote:{text:string;recorded_at:string;recorded_step:number}|null=null;
 const budgetSnapshot=async()=>{
  const state=episode.read();
  const snapshot={sampled_at:new Date().toISOString(),cell_seconds_remaining:(ctx.ptcRuntime as Python).cellSecondsRemaining,model_requests_used:requests,model_request_limit:config.maxRequests,cells_used:cells,cell_limit:config.maxCells,native_steps_used:state.step,native_step_limit:state.step_limit};
  return {...snapshot,...await config.readUpstreamBudget()};
 };
 ctx.plugin(Fs,{cwd:workspace});
 ctx.plugin(Projections);
 ctx.plugin(Sessions);
 ctx.plugin(Llm);
 ctx.plugin(Attachments,{dshHome:episode.directory});
 ctx.plugin(Prompt,{includeHarnessIdentity:false,includeRuntimeContext:false,personaPrefix:await systemPrompt(root)});
 ctx.plugin(WorkingDirectory,{defaultDirectory:workspace});
 ctx.plugin(Python,{python,robotTask:episode.read().instruction,cwd:workspace,timeoutMs:config.cellSeconds*1000,cpuSeconds:config.ptcCpuSeconds,cpuThreads:config.ptcThreads,sandboxConfig:config.sandboxConfig,launch:config.pythonLaunch});
 ctx.plugin(Tools,{mode:'ptc',maxParallelSubCalls:1});
 ctx.on('system-prompt/assemble',async (_assembly:any,_context:any,next:any)=>{
  const assembly=await next();
  for(const section of assembly.sections){
   if(section.name==='tools:sdk')section.text=apiReference;
   if(section.name==='tools:ptc-only')section.text='Use run_code for program execution and physical robot operations through the predefined robo interface inside Python; await methods marked async. Provide code and a concise description for each cell.'+(config.jev?' jev_analyze and transition_observe are direct-only read-only consultations; run_code after.observe explicitly schedules the same watch after Python and returns its evidence in the same response.':'');
  }
  for(const tool of assembly.tools)if(tool.name==='run_code'){
   tool.description='Execute a persistent episode-local Python policy over robo. Register current objects, create operation contracts and compose perform calls in functions/loops. Skills construct geometry, poses and local recovery; successful effects return to Python, unresolved decisions hand off to Astra. Custom low-level calls share the same backend and evidence. continue_with starts a new code segment without sampling Astra; handoff unwinds the segment, not a resumable stack. Each segment consumes a cell. Exceptions/cancellation stop continuation; physical effects remain. Await all work. Native success ends automatically; finish accepts failure/stuck without movement. Optional after={observe:{id,evidence?,long_context?},cameras:[...]} requests read-only evidence after execution; handoff can provide dynamic evidence. '+(config.pythonLaunch?.description??'Only the documented robot interface is available; system, network and simulator access are prohibited.');
   tool.parameters.properties.code.description='Initial Python segment using predefined robo, np, math, time, log, display and finish. Top-level await is supported; top-level return is invalid. Define reusable episode functions and continue only through your explicit code.';
   tool.parameters.properties.description.description='The physical operation or decision this program serves.';
  }
  return assembly;
 });
 ctx.plugin(Pi,{providers:{evo:{api:'openai-completions',apiKeyEnv:'OPENAI_API_KEY',baseURL:process.env.OPENAI_BASE_URL,maxRequestImageBytes:Number.MAX_SAFE_INTEGER,requestImagePixelBudget:Number.MAX_SAFE_INTEGER,requestImageMaxBytes:Number.MAX_SAFE_INTEGER,
  timeoutMs:(config.apiRequestSeconds+30)*1000,streamIdleTimeoutMs:(config.apiRequestSeconds+30)*1000,retryPolicy:{mode:'normal',maxRetries:0},models:[{id:config.model,name:config.model,contextWindow:262144,maxTokens:config.maxTokens,input:['text','image'],reasoningEfforts:{low:'low',medium:'medium',high:'high',xhigh:'xhigh',max:'max'}}]}}});
 ctx.plugin(Agent);
 ctx.plugin(Persistence,{root:path.join(episode.directory,'sessions'),compression:'zstd'});
 ctx.plugin(Loop,{agents:[],maxParallelToolCalls:1});
 ctx.on('llm/stream',async function* (_options:any,next:any) {
  const calls=new Map<number,{raw:string;ended:boolean}>();
  for await(const chunk of next()) {
   if(chunk.type==='block-start'&&chunk.blockType==='tool-call')calls.set(chunk.index,{raw:'',ended:false});
   if(chunk.type==='tool-call-delta')calls.get(chunk.index)!.raw+=chunk.argumentsDelta;
   if(chunk.type==='block-end'&&chunk.block.type==='tool-call')calls.get(chunk.index)!.ended=true;
   if(chunk.type==='finish'&&chunk.reason.kind==='max-tokens'&&calls.size) {
    const complete=[...calls.values()].every(call=>{
     if(!call.ended)return false;
     try {const args=JSON.parse(call.raw);return args!==null&&typeof args==='object'&&!Array.isArray(args);}
     catch {return false;}
    });
    if(complete){yield {...chunk,reason:{kind:'tool-calls'}};continue;}
   }
   yield chunk;
  }
 });
 ctx.on('session/event',(_session:any,event:any)=>evidence.sessionEvent(event));
 ctx.on('agent/error',(event:any)=>{failure=String(event.error??event);episode.finish('runtime','agent_error');});
 ctx.on('agent/pre-step',async (_event:any,next:any)=>{
  if(episode.ended) return {kind:'reject'};
  if(config.maxRequests!==null&&requests>=config.maxRequests){episode.finish('runtime','request_budget');return {kind:'reject'};}
  requests++;return next();
 });
 await new Promise<void>((resolve,reject)=>{const timer=setTimeout(()=>reject(new Error('dsh services did not mount')),10000);ctx.inject(['agentLoop','tools','attachments','workingDirectory','ptcRuntime'],()=>{clearTimeout(timer);resolve();});});
 const presentation=new AstraPresentation(evidence,ctx.attachments);
 const execution=new CapabilityExecution(ctx.tools,evidence,()=>transitions.association());
 const observer=new ObservationCoordinator(evidence,transitions,presentation,config);
 (ctx.tools as Tools).beginSegment=async(args,callId,parent,index)=>{
  if(episode.ended)throw new Error('Episode ended; no continuation is permitted');
  if(cells>=config.maxCells){episode.finish('runtime','cell_budget');throw new Error('Python cell allowance exhausted');}
  cells++;evidence.beginProgram(args,callId,parent,index,transitions.association());
 };
 (ctx.tools as Tools).endSegment=async(callId,result,error)=>evidence.endProgram(callId,result,error);
 (ctx.tools as Tools).afterCell=(request,exec)=>observer.afterCell(request,exec);
 const tool=execution.register;
 registerRobotCapabilities(tool,evidence,presentation,budgetSnapshot,transitions,config.cellSeconds);
 registerDecisionTools(tool,evidence,transitions,presentation,observer,Boolean(config.jev));
 tool('recovery_note','Optionally replace your current episode recovery note, or read it without text. It is your revisable account, not verified physical state. Recording time and step describe the update. The host retains it across Python restarts; it does not select actions or decide when to stop.',{text:{type:'string'}},(a:any)=>{
  if(a.text!==undefined)recoveryNote={text:a.text,recorded_at:new Date().toISOString(),recorded_step:episode.read().step};
  return recoveryNote;
 });
 const handle=await ctx.agents.create({sessionId:path.basename(episode.directory) as any,meta:{cwd:workspace},agentOptions:{provider:'evo',model:config.model,reasoningEffort:config.reasoningEffort,maxTokens:config.maxTokens}});
 const stop=()=>handle.agent.cancel({kind:'hook',reason:episode.reason});
 episode.stopped.signal.addEventListener('abort',stop,{once:true});
 ctx.on('system-prompt/assemble',async(_assembly:any,_context:any,next:any)=>{
  const assembly=await next();
  assembly.contexts.push({name:'episode-feedback',text:JSON.stringify({budget:await budgetSnapshot(),recovery_note:{source:'Your own revisable note; not verified physical state',current:recoveryNote}}),interpolate:false});
  assembly.contexts.push({name:'decision-evidence',text:JSON.stringify(presentation.context(transitions)),interpolate:false});
  return assembly;
 });
 try {
  if(episode.ended)return;
  const initialStep=evidence.step;
  const initialImages=await presentation.pictures([evidence.snapshot(initialStep,Object.keys(evidence.raw(initialStep).images))]);
  handle.agent.followup(createUserMessage({source:{kind:'user'},content:[{type:'text',text:['# Current episode',`Robot: dual-arm ARX-X5; RGB only; no VLA.`,`Official Detail Description: ${JSON.stringify(episode.read().instruction)}`,`Initial public state: ${JSON.stringify(robot.publicState())}`,`Jev visual consultation: ${config.jev?'enabled ('+config.jev.model+'); jev_analyze and transition_observe are directly callable only, outside Python':'disabled for this profile'}.`,`Current IK planning ranges (radians, an empirical search domain, not simulator hard limits): ${JSON.stringify(robot.ranges)}`,`Limits: ${config.maxRequests===null?'unlimited':config.maxRequests} model requests, ${config.maxCells} Python cells (including observation-only cells), ${config.cellSeconds} seconds per cell, ${episode.read().step_limit} native actions. Limits are not reset by a Python restart.`,`Attached cameras show the initial state of this episode, at original 640x480 pixels. They are the same arrays returned by await robo.image(camera,step=0). Row/col coordinates refer directly to these pixels.`].filter(Boolean).join('\n')},...initialImages.flatMap(({camera,attachment})=>[{type:'text' as const,text:camera},{type:'image' as const,attachment}])]}));
  await handle.agent.whenIdle();
  while(!episode.ended&&!failure&&nudges<config.maxNudges){
   nudges++;
   handle.agent.followup(createUserMessage({source:{kind:'user'},content:[{type:'text',text:'The policy remains active. Native success has not ended the episode; observation/computation alone does not trigger a new native check. You choose actions, observations, program composition and recovery. run_code executes Python; finish(status, summary) with status failure or stuck records your decision to stop without a physical action. An idle text reply does not finish the episode.'}]}));
   await handle.agent.whenIdle();
  }
  if(!episode.ended)episode.finish('runtime',failure?'agent_error':'policy_return');
 } finally {
  episode.stopped.signal.removeEventListener('abort',stop);await handle.dispose();await ctx.fiber.dispose();
  const resultFile=path.join(episode.directory,'agent_result.json');
  await writeFile(resultFile+'.tmp',JSON.stringify({reason:episode.reason,termination_source:episode.termination?.source,failure:failure??episode.termination?.error??null,requests,cells,nudges,harness_version:'4',evidence:evidence.export(),transitions:transitions.export()}));
  await rename(resultFile+'.tmp',resultFile);
 }
}
