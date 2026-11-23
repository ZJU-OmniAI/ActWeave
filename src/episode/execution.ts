import {defineTool} from '@deepseek-ai/dsh-tools';
import {toolValue} from '../tools/value.ts';
import {executionError,invocationScope,programScope} from '../runtime/execution.ts';
import type {EpisodeEvidence,Association} from './evidence.ts';

export type ExecutionPolicy={canonical?:(args:any)=>{tool:string;arguments:any};association?:(args:any)=>Association;kind?:'motion'|'measurement';rawMotion?:boolean;sourceSteps?:(args:any,start:number)=>number[]};
export type Register=(name:string,description:string,parameters:any,execute:any,render?:any,policy?:ExecutionPolicy)=>void;

export class CapabilityExecution {
 constructor(private registry:any,private evidence:EpisodeEvidence,private association:()=>Association) {}
 register:Register=(name,description,parameters,execute,render=(value:any)=>[{type:'text',text:JSON.stringify(value)}],policy={})=>{
  this.registry.register(defineTool({name,description,parameters,output:{schema:{type:'json'},render:(_args:any,value:any)=>(value?.execution_error?[{type:'text',text:JSON.stringify(value)}]:render(value))},execute:async(args:any,exec:any)=>{
   const robot=this.evidence.robot,episode=this.evidence.episode,startStep=this.evidence.step;
   const before=policy.kind==='motion'?this.evidence.state():null;
   const canonical=policy.canonical?.(args)??{tool:name,arguments:args};
   const receipt=policy.kind?this.evidence.begin(policy.kind,canonical.tool,canonical.arguments,exec.callId,policy.sourceSteps?.(args,startStep)??[startStep],(policy.association?.(args)??this.association())):null;
   const signal=AbortSignal.any([episode.stopped.signal,...[exec.signal,programScope.getStore()].filter((value):value is AbortSignal=>Boolean(value))]);
   try {
    signal.throwIfAborted();
    const run=()=>execute(args,{...exec,signal});
    const value=receipt?await invocationScope.run({receipt_id:receipt.receipt_id,actions:this.evidence.actions(receipt),signal},run):await run();
    const result=toolValue(before&&!policy.rawMotion?{...value,start_step:startStep,end_step:this.evidence.step,motion_feedback:robot.motionFeedback(before,canonical.arguments.max_actions??canonical.arguments.steps,value.reason??null)}:value);
    if(receipt){
     this.evidence.returned(receipt,result);
     if(policy.kind==='motion')result.execution={...result.execution,receipt_id:receipt.receipt_id,...receipt.execution};
    }
    return result;
   } catch(error) {
    const detail={...executionError(error),...(receipt?{receipt_id:receipt.receipt_id}:{})};
    if(receipt){
     if(before)receipt.result={start_step:startStep,end_step:this.evidence.step,state:this.evidence.state(),motion_feedback:robot.motionFeedback(before,canonical.arguments.max_actions??canonical.arguments.steps,detail.code)};
     this.evidence.failed(receipt,detail);
    }
    return {execution_error:detail};
   }
  }}));
 };
}
