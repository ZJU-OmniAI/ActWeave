import {receiptFacts,operationFacts,capabilityIssue} from '../agent/jev-context.ts';
import type {Robot} from '../robot/control.ts';
import {apply,quatPose} from '../robot/math.ts';
import type {MotionSample} from '../agent/operation-evidence.ts';
import {executionOutcome,type ExecutionError,type ExecutionOutcome,type NativeAction} from '../runtime/execution.ts';
import type {JevQuery} from '../agent/jev.ts';

export const publicCameras=['cam_head','cam_left_wrist','cam_right_wrist'];
export type FrameRef={step:number;camera:string};
export type Association={transition_id:string;revision:number}|null;
export type Receipt={receipt_id:number;call_id:string;program_call_id:string|null;kind:'motion'|'measurement';tool:string;arguments:any;start_step:number;end_step:number|null;evidence_steps:number[];transition_id:string|null;revision:number|null;status:'running'|'returned'|'raised';execution:ExecutionOutcome;evidence_status:'available'|'partial'|'unavailable';result?:any;error?:ExecutionError};
export type Consultation={consultation_id:number;call_id:string;query:JevQuery|null;step:number;association:Association;status:'started'|'returned'|'error'|'unavailable';result?:any;error?:ExecutionError};

export function cameraNames(value:any) {
 if(!Array.isArray(value)||!value.length||value.some(name=>!publicCameras.includes(name))||new Set(value).size!==value.length)throw new Error('cameras must contain distinct public camera names');
 return value as string[];
}
export function frameRefs(value:any,current:number) {
 if(!Array.isArray(value))throw new Error('frames must be an array');
 const frames=value.map((frame:any)=>{
  if(!frame||!publicCameras.includes(frame.camera)||!Number.isInteger(frame.step)||frame.step< -1||frame.step>current)throw new Error('frames require public cameras and existing steps, or -1 for current');
  return {camera:frame.camera,step:frame.step===-1?current:frame.step};
 });
 return [...new Map(frames.map(frame=>[`${frame.step}:${frame.camera}`,frame])).values()];
}

export class EpisodeEvidence {
 private receipts:Receipt[]=[];
 private actionRecords=new Map<number,NativeAction[]>();
 private completed=new Set<number>();
 private consultations:Consultation[]=[];
 private programs=new Map<string,any>();
 private activeProgram:string|null=null;
 private parents=new Map<string,string>();
 private operationEvents:any[]=[];
 private decisionReceipt=0;
 private decisionConsultation=0;
 constructor(readonly robot:Robot) {}
 get episode(){return this.robot.episode;}
 get step(){return this.episode.read().step;}
 raw(step=-1){return this.episode.read(step);}
 state(step=-1){return this.robot.publicState(step);}
 calibration(camera:string,step=-1) {
  return this.robot.calibration(camera,step);
 }
 image(camera:string,step=-1) {
  const observation=this.raw(step);
  return {camera,step:observation.step,png_base64:observation.images[camera]};
 }
 snapshot(step:number,names:string[]) {
  if(!Number.isInteger(step)||step< -1||step>this.step)throw new Error('step must be -1 or an existing public step');
  const observation=this.raw(step),{ended,...state}=this.state(observation.step);
  const requestedOpenings=Object.fromEntries(['left','right'].map(side=>{const {requested_opening,...measured}=state[side];state[side]=measured;return [side,requested_opening];}));
  return {step:observation.step,state,runtime:{episode_ended:ended,requested_openings:requestedOpenings,captured_at_step:this.step},
   cameras:names.map(camera=>({...this.calibration(camera,observation.step),...this.image(camera,observation.step)}))};
 }
 snapshots(frames:FrameRef[]) {
  return [...new Set(frames.map(frame=>frame.step))].map(step=>this.snapshot(step,frames.filter(frame=>frame.step===step).map(frame=>frame.camera)));
 }
 motionSamples(start:number,end:number):MotionSample[] {
  return Array.from({length:end-start+1},(_,index)=>{
   const step=start+index,state=this.episode.stateAt(step);
   const arm=(side:string)=>{const pose=state[side+'_ee_pose'];return {tcp:apply(quatPose(pose),[this.robot.offset,0,0]),quaternion:pose.slice(3)};};
   return {step,left:arm('left'),right:arm('right')};
  });
 }
 async commands(start:number,end:number) {
  return this.episode.actions.filter(row=>row.source_step>=start&&row.source_step<end&&row.state!=='cancelled'&&row.state!=='queued').map(row=>({action_id:row.id,step:row.source_step,action:row.command,status:row.state}));
 }
 begin(kind:Receipt['kind'],tool:string,args:any,callId:string,sources:number[],association:Association) {
  const receipt:Receipt={receipt_id:this.receipts.length+1,call_id:callId,program_call_id:this.activeProgram??this.parents.get(callId)??null,kind,tool,arguments:structuredClone(args),
   start_step:this.step,end_step:null,evidence_steps:sources,transition_id:association?.transition_id??null,revision:association?.revision??null,status:'running',execution:executionOutcome([],this.step,false,null),evidence_status:'available'};
  this.actionRecords.set(receipt.receipt_id,[]);
  this.receipts.push(receipt);return receipt;
 }
 operationEvent(event:any,receiptId:number|null) {
  const row={event_id:this.operationEvents.length+1,receipt_id:receiptId,...structuredClone(event)};
  this.operationEvents.push(row);return row.event_id;
 }
 events(association?:Association) {return this.operationEvents.filter(row=>association===undefined||(row.association?.transition_id===association?.transition_id&&row.association?.revision===association?.revision));}
 actions(receipt:Receipt){return this.actionRecords.get(receipt.receipt_id)!;}
 private refresh(receipt:Receipt) {
  receipt.execution=executionOutcome(this.actions(receipt),receipt.start_step,this.completed.has(receipt.receipt_id),receipt.execution.reason);
  return receipt;
 }
 returned(receipt:Receipt,result:any) {
  receipt.end_step=this.step;receipt.status='returned';receipt.result=result;
  const complete=receipt.kind==='measurement'||(result.execution?.status!==undefined?result.execution.status==='completed':result.reached??result.path_complete??(!result.reason||result.reason==='requested_steps'));
  if(complete)this.completed.add(receipt.receipt_id);
  receipt.execution.reason=result.reason??null;this.refresh(receipt);
 }
 failed(receipt:Receipt,error:ExecutionError) {
  receipt.end_step=this.step;receipt.status='raised';receipt.error=error;receipt.execution.reason=error.code;
  if(error.code==='evidence_storage_error')receipt.evidence_status='partial';
  this.refresh(receipt);
 }
 executions(association?:Association,after=0) {
  return this.receipts.map(row=>this.refresh(row)).filter(row=>{
   if(row.receipt_id<=after)return false;
   if(association===undefined)return true;
   return association===null?row.transition_id===null:row.transition_id===association.transition_id&&row.revision===association.revision;
  });
 }
 receipt(id:number) {
  if(!Number.isInteger(id)||id<1||id>this.receipts.length)throw new Error('Unknown evidence receipt: '+id);
  return this.refresh(this.receipts[id-1]);
 }
 beginConsultation(query:JevQuery|null,callId:string,association:Association) {
  const record:Consultation={consultation_id:this.consultations.length+1,call_id:callId,query:structuredClone(query),step:this.step,association,status:'started'};
  this.consultations.push(record);return record;
 }
 consultation(id:number) {
  if(!Number.isInteger(id)||id<1||id>this.consultations.length)throw new Error('Unknown consultation: '+id);
  return this.consultations[id-1];
 }
 beginProgram(args:any,callId:string,parent:string,index:number,association:Association) {
  this.programs.set(callId,{call_id:callId,parent_call_id:parent,segment_index:index,arguments:structuredClone(args),association,
   start_step:this.step,end_step:null,status:'running'});
  this.activeProgram=callId;
 }
 programBoundary(value:any,association:Association) {
  if(this.activeProgram===null)throw new Error('Program boundary requires an active Python segment');
  const program=this.programs.get(this.activeProgram)!;
  if(program.boundary)throw new Error('This segment already declared a boundary');
  program.boundary={...structuredClone(value),association,step:this.step,source:'Astra-authored continuation and assertions, not verified physical state'};
  return program.boundary;
 }
 endProgram(callId:string,result:any,error:any) {
  const program=this.programs.get(callId)!;
  Object.assign(program,{end_step:this.step,status:error?'error':'returned',...(result===undefined?{}:{output:result}),...(error===undefined?{}:{error})});
  this.activeProgram=null;
  return error?null:program.boundary??null;
 }
 operationPrograms(association:Association) {
  return [...this.programs.values()].filter(row=>[row.association,row.boundary?.association].some(value=>value?.transition_id===association?.transition_id&&value?.revision===association?.revision)||this.receipts.some(receipt=>receipt.program_call_id===row.call_id&&receipt.transition_id===association?.transition_id&&receipt.revision===association?.revision));
 }
 sessionEvent(event:any) {
  const data=event.data;
  if(event.type==='assistant/message'){this.decisionReceipt=this.receipts.length;this.decisionConsultation=this.consultations.length;}
  if(event.type==='tool/ptc-dispatch-start'||event.type==='tool/ptc-dispatch') {
   this.parents.set(data.subCallId,data.rootCallId);
   const receipt=this.receipts.find(row=>row.call_id===data.subCallId);
   if(receipt&&receipt.program_call_id===null)receipt.program_call_id=data.rootCallId;
  }
 }
 context() {
  this.receipts.forEach(row=>this.refresh(row));
  const receipt=this.receipts.at(-1),consultation=this.consultations.at(-1);
  const fresh=this.receipts.filter(row=>row.receipt_id>this.decisionReceipt);
  const executions=fresh.filter(row=>row.status==='raised'||row.execution.progress!=='complete'||row.evidence_status!=='available'||capabilityIssue(row.result)).map(receiptFacts);
  const groups=new Map<string,any>();
  for(const row of fresh){
   const key=JSON.stringify([row.transition_id,row.revision,row.program_call_id]);
   let group=groups.get(key);
   if(!group){group={transition_id:row.transition_id,revision:row.revision,program_call_id:row.program_call_id,receipt_ids:[],tools:{},confirmed_actions:0,start_step:row.start_step,end_step:row.end_step};groups.set(key,group);}
   group.receipt_ids.push(row.receipt_id);group.tools[row.tool]=(group.tools[row.tool]??0)+1;
   group.confirmed_actions+=row.execution.confirmed_steps;group.end_step=row.end_step;
  }
  const latestProgram=[...this.programs.values()].at(-1);
  return {sampled_step:this.step,in_flight_action:Boolean(this.episode.pending),
   unconfirmed_native_actions:this.episode.actions.filter(row=>row.state==='dispatched'||row.state==='unconfirmed'),termination:this.episode.termination,scope:{after_receipt:this.decisionReceipt,after_consultation:this.decisionConsultation},execution_groups:[...groups.values()],execution_exceptions:executions,
   program:latestProgram?{call_id:latestProgram.call_id,status:latestProgram.status,boundary:latestProgram.boundary??null,error:latestProgram.error??null}:null,
   consultations:this.consultations.filter(row=>row.consultation_id>this.decisionConsultation).map(({consultation_id,step,association,status,error})=>({consultation_id,step,association,status,error,answer_source:'original consultation tool result; transition_read'})),
   operation_exceptions:this.operationEvents.filter(row=>row.receipt_id>this.decisionReceipt&&(row.kind==='error'||row.kind==='decision'||row.kind==='binding_invalidated'||row.kind==='measurement_unresolved'||row.kind==='operation_error'||row.kind==='operation_result'&&capabilityIssue(row.value)||row.kind==='receipt'&&capabilityIssue(row.value.result))).map(operationFacts),
   last_execution:receipt?{receipt_id:receipt.receipt_id,tool:receipt.tool,status:receipt.status,start_step:receipt.start_step,end_step:receipt.end_step,evidence_steps:receipt.evidence_steps,program_call_id:receipt.program_call_id}:null,
   last_consultation:consultation?{consultation_id:consultation.consultation_id,step:consultation.step,status:consultation.status}:null,
   instruction:'Execution groups summarize counts and sources, not object effects. Exceptions include partial, unknown, raised and evidence-unavailable calls. Caller-selected facts are in program output; complete intermediate outputs, programs and receipts remain in transition_read. Boundary progress is an Astra assertion, not measured truth.'};
 }
 read(afterReceipt=0,afterConsultation=0) {
  return structuredClone({sampled_step:this.step,programs:[...this.programs.values()],operation_events:this.operationEvents,receipts:this.executions(undefined,afterReceipt),consultations:this.consultations.filter(row=>row.consultation_id>afterConsultation),
   native_actions:this.episode.actions,termination:this.episode.termination,scope:{after_receipt:afterReceipt,after_consultation:afterConsultation}});
 }
 export(){return this.read();}
}
