import {appendFile} from 'node:fs/promises';
import path from 'node:path';
import {ObservationStore} from './observations.ts';
import {ExecutionFault,executionError,fault,invocationScope,type NativeAction,type EpisodeTermination,type ExecutionError} from '../runtime/execution.ts';

type Pending={record:NativeAction;resolve:(value:any)=>void;reject:(error:Error)=>void};

export class Episode {
 observation:any;
 private observations:ObservationStore;
 readonly actions:NativeAction[]=[];
 pending?:Pending;
 private dispatching=false;
 lastAction?:Record<string,number[]>;
 termination:EpisodeTermination|null=null;
 stopped=new AbortController();
 constructor(public directory:string) {this.observations=new ObservationStore(directory);}
 get ended(){return this.termination!==null;}
 get reason(){return this.termination?.reason??'';}
 async update(observation:any) {
  const pending=this.pending;
  const record=pending?.record??this.actions.at(-1);
  if(record&&(record.state==='dispatched'||record.state==='unconfirmed')) {
   if(observation.step!==record.source_step+1&&!this.ended){
    record.state='unconfirmed';
    const error=fault('observation_sequence','Dispatched action requires its next native observation');
    pending?.reject(error);throw error;
   }
   if(observation.step===record.source_step+1){record.state='acknowledged';record.confirmed_step=observation.step;}
  }
  this.observation=observation;
  try {await this.observations.append(observation);}
  catch(error) {
   if(pending&&pending.record.state==='acknowledged'){
    this.pending=undefined;
    pending.reject(new ExecutionFault({type:'ObservationError',code:'evidence_storage_error',message:'Action acknowledged but observation storage failed',cause:executionError(error)}));
   }
   throw error;
  }
  if(pending&&pending.record.state==='acknowledged'){
   this.pending=undefined;pending.resolve(observation);
  }
 }
 read(step=-1) {
  if(step<0||step===this.observation?.step){if(!this.observation)throw fault('observation_unavailable','Observation unavailable');return this.observation;}
  return this.observations.read(step);
 }
 stateAt(step:number) {return step===this.observation?.step?this.observation.state:this.observations.stateAt(step);}
 async action(command:Record<string,number[]>,signal?:AbortSignal) {
  const invocation=invocationScope.getStore();
  const cancellation=AbortSignal.any([this.stopped.signal,...(signal?[signal]:[]),...(invocation?[invocation.signal]:[])]);
  cancellation.throwIfAborted();
  if(this.pending)throw fault('action_channel_busy','A native action is awaiting dispatch or acknowledgement');
  if(this.read().step>=this.read().step_limit)throw fault('native_action_limit','Official native action allowance exhausted');
  const record:NativeAction={id:this.actions.length+1,receipt_id:invocation?.receipt_id??null,source_step:this.read().step,confirmed_step:null,state:'queued',command:structuredClone(command)};
  this.actions.push(record);invocation?.actions.push(record);
  return new Promise<any>((resolve,reject)=>{
   const cleanup=()=>cancellation.removeEventListener('abort',abort);
   const pending:Pending={record,resolve:value=>{cleanup();record.cancel_reason?reject(fault('cancelled','Call cancelled; native action acknowledgement is recorded')):resolve(value);},reject:error=>{cleanup();reject(error);}};
   const abort=()=>{
    record.cancel_reason=executionError(cancellation.reason);
    if(record.state==='queued'){
     record.state='cancelled';this.pending=undefined;pending.reject(fault('cancelled','Call cancelled before dispatch'));
    }
   };
   this.pending=pending;cancellation.addEventListener('abort',abort,{once:true});
   if(cancellation.aborted)abort();
  });
 }
 async take() {
  if(this.ended)return {status:'finished',reason:this.reason,termination:this.termination};
  const pending=this.pending;
  if(this.dispatching||!pending||pending.record.state!=='queued')return {status:'waiting'};
  const record=pending.record;this.dispatching=true;
  try {
   await appendFile(path.join(this.directory,'actions.jsonl'),JSON.stringify({action_id:record.id,receipt_id:record.receipt_id,step:record.source_step,state:'prepared',action:record.command})+'\n');
   if(record.state!=='queued'||this.ended)return this.ended?{status:'finished',reason:this.reason,termination:this.termination}:{status:'waiting'};
   record.state='dispatched';this.lastAction=structuredClone(record.command);
   return {status:'action',action:record.command};
  } catch(error){
   record.state='cancelled';this.pending=undefined;
   pending.reject(new ExecutionFault({type:'DispatchError',code:'dispatch_record_error',message:'Action was not sent because dispatch recording failed',cause:executionError(error)}));throw error;
  } finally {this.dispatching=false;}
 }
 finish(source:EpisodeTermination['source'],reason:string,error?:ExecutionError) {
  if(this.ended)return;
  this.termination={source,reason,step:this.observation?.step??null,...(error?{error}:{})};
  const pending=this.pending;
  if(pending){
   pending.record.state=pending.record.state==='queued'?'cancelled':'unconfirmed';
   this.pending=undefined;pending.reject(fault('episode_ended',reason));
  }
  this.stopped.abort(fault('episode_ended',reason));
 }
}
