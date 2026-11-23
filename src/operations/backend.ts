import {spawn,type ChildProcessWithoutNullStreams} from 'node:child_process';
import {createInterface} from 'node:readline';
import path from 'node:path';
import type {Episode} from '../bridge/episode.ts';
import {ExecutionFault,executionError,fault,invocationScope,type Invocation} from '../runtime/execution.ts';
import type {Association} from '../episode/evidence.ts';

type Active={signal:AbortSignal;scope?:Invocation;association:Association;event:(event:any)=>number|Promise<number>;resolve:(value:any)=>void;reject:(error:unknown)=>void};

export class OperationBackend {
 metadata:any;
 private child:ChildProcessWithoutNullStreams;
 private active:Active|null=null;
 private closed:Promise<void>;
 private stderr='';
 private failure:unknown=null;
 private stopRequested=false;
 private readyResolve!:(value:any)=>void;
 private readyReject!:(error:unknown)=>void;
 private ready:Promise<any>;
 constructor(readonly episode:Episode,root:string,python:string,private perceptionUrl:string,threads:number) {
  this.ready=new Promise((resolve,reject)=>{this.readyResolve=resolve;this.readyReject=reject;});
  this.child=spawn(python,['-u','-m','operation_runtime.service'],{cwd:path.join(root,'python'),detached:true,
   env:{...process.env,PYTHONNOUSERSITE:'1',OPENBLAS_NUM_THREADS:String(threads),OMP_NUM_THREADS:String(threads)},stdio:['pipe','pipe','pipe']});
  this.closed=new Promise(resolve=>this.child.once('close',()=>resolve()));
  this.child.stderr.on('data',data=>{this.stderr=(this.stderr+data).slice(-12000);});
  this.child.on('error',error=>this.fail(error));
  this.child.stdin.on('error',error=>this.fail(error));
  this.child.on('close',(code,signal)=>{if(!this.stopRequested)this.fail(fault('operation_worker_exit',`Operation worker exited ${code}/${signal}: ${this.stderr}`));});
  createInterface({input:this.child.stdout}).on('line',line=>{void this.frame(line).catch(error=>this.fail(error));});
 }
 private send(value:any) {this.child.stdin.write(JSON.stringify(value)+'\n');}
 private fail(error:unknown) {
  if(this.failure)return;
  this.failure=error;this.readyReject(error);this.active?.reject(error);
  const detail=executionError(error);
  this.episode.finish('runtime',detail.code,detail);
  void this.close();
 }
 async initialize() {
  const timer=setTimeout(()=>this.fail(fault('operation_startup_deadline','Operation worker initialization exceeded 30 seconds')),30000);
  try {this.send({observation:this.episode.read()});this.metadata=await this.ready;}
  finally {clearTimeout(timer);}
 }
 private async frame(line:string) {
  const frame=JSON.parse(line);
  if(frame.type==='ready'){this.readyResolve(frame.metadata);return;}
  const active=this.active;
  if(!active||this.stopRequested)return;
  if(frame.type==='result'){
   if(frame.error)active.reject(new ExecutionFault(frame.error));else active.resolve(frame.value);
   return;
  }
  const run=async()=>{
   active.signal.throwIfAborted();
   const data=frame.payload;
   if(frame.type==='event')return active.event({...data,association:active.association});
   if(frame.type==='snapshot'){
    if(!Number.isInteger(data.step)||data.step<0||data.step>this.episode.read().step)throw fault('invalid_observation_step','Historical observation step is invalid');
    return this.episode.read(data.step);
   }
   if(data.step!==this.episode.read().step)throw fault('operation_stale_observation','Capability request does not match current native step');
   if(frame.type==='action'){
    const command=data.command;
    for(const arm of ['left','right']){
     const joints=command[arm+'_arm_joint_state'],opening=command[arm+'_ee_joint_state'];
     if(!Array.isArray(joints)||joints.length!==6||joints.some((v:any)=>!Number.isFinite(v))||!Array.isArray(opening)||opening.length!==1||!Number.isFinite(opening[0])||opening[0]<0||opening[0]>1)throw fault('invalid_native_action','Expected six finite joints and one opening per arm');
    }
    return this.episode.action(command,active.signal);
   }
   if(frame.type==='segment'){
    if(!(data.camera in this.episode.read().images))throw fault('invalid_camera','Unknown public camera');
    const query=Object.fromEntries(Object.entries(data.query).filter(([,value])=>value!==null));
    const response=await fetch(this.perceptionUrl+'/segment',{method:'POST',headers:{'content-type':'application/json','connection':'close'},body:JSON.stringify({image:this.episode.read().images[data.camera],...query}),signal:AbortSignal.any([active.signal,AbortSignal.timeout(90000)])});
    if(!response.ok)throw fault('segmentation_error',`Segmentation HTTP ${response.status}: ${await response.text()}`);
    return response.json();
   }
   throw fault('operation_protocol','Unknown operation event: '+frame.type);
  };
  const actionCount=this.episode.actions.length;
  let reply;
  try {reply={ok:true,value:active.scope?await invocationScope.run(active.scope,run):await run()};}
  catch(error){
   const record=frame.type==='action'&&this.episode.actions.length>actionCount?this.episode.actions.at(-1):null;
   reply={ok:false,error:{...executionError(error),...(frame.type==='action'?{native_action:{id:record?.id??null,state:record?.state??'not_sent',source_step:record?.source_step??null,confirmed_step:record?.confirmed_step??null}}:{})}};
  }
  if(this.active===active&&!this.stopRequested&&!active.signal.aborted)this.send({type:'reply',...reply});
 }
 async call(method:string,args:any,options:{signal:AbortSignal;seconds:number;maxActions:number;association:Association;event:(event:any)=>number|Promise<number>}) {
  if(this.failure)throw this.failure;
  if(this.stopRequested)throw fault('operation_worker_closed','Operation worker is closed');
  if(this.active)throw fault('operation_busy','Only one capability may execute per episode');
  const signal=AbortSignal.any([options.signal,this.episode.stopped.signal,AbortSignal.timeout(Math.ceil(options.seconds*1000))]);
  signal.throwIfAborted();
  let abort:()=>void=()=>{};
  try {
   return await new Promise<any>((resolve,reject)=>{
    this.active={signal,scope:invocationScope.getStore(),association:options.association,event:options.event,resolve,reject};
    abort=()=>{
     const detail=executionError(signal.reason);
     const code=signal.reason instanceof ExecutionFault?detail.code:signal.reason?.name==='TimeoutError'?'operation_deadline':detail.code==='cancelled'?'cancelled':'operation_cancelled';
     this.fail(new ExecutionFault({...detail,code}));
    };
    signal.addEventListener('abort',abort,{once:true});
    this.send({type:'call',method,arguments:args,observation:this.episode.read(),seconds:options.seconds,max_actions:options.maxActions,association:options.association});
   });
  } finally {signal.removeEventListener('abort',abort);this.active=null;}
 }
 async close() {
  if(!this.stopRequested){
   this.stopRequested=true;
   if(this.child.pid!==undefined&&this.child.exitCode===null&&this.child.signalCode===null)this.child.kill('SIGTERM');
  }
  const timer=setTimeout(()=>{if(this.child.exitCode===null&&this.child.signalCode===null)this.child.kill('SIGKILL');},2000);
  try {await this.closed;} finally {clearTimeout(timer);}
 }
}
