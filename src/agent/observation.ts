import {receiptFacts} from './jev-context.ts';
import {ExecutionFault,executionError,fault} from '../runtime/execution.ts';
import {cameraNames,type EpisodeEvidence,type Association} from '../episode/evidence.ts';
import type {AgentRuntime} from '../runtime/agent.ts';
import {analyzeJev,type JevQuery} from './jev.ts';
import type {TransitionStore} from './transitions.ts';
import {AstraPresentation} from './presentation.ts';
import type {ObservationRequest} from '../tools/consultation.mjs';

export class ObservationCoordinator {
 constructor(private evidence:EpisodeEvidence,private transitions:TransitionStore,private presentation:AstraPresentation,private config:AgentRuntime) {}
 private async consult(query:JevQuery,exec:any,association:Association) {
  const record=this.evidence.beginConsultation(query,exec.callId,association);
  if(!this.config.jev){record.status='unavailable';record.error=executionError(fault('consultation_unavailable','Jev is disabled in this profile; no consultation was attempted.'));return {record};}
  try {
   record.result=await analyzeJev(this.evidence,this.config.jev,query,AbortSignal.any([this.evidence.episode.stopped.signal,exec.signal]),exec.callId);
   record.status='returned';
  }catch(error){record.status='error';record.error=executionError(error);return {record,error};}
  return {record};
 }
 async afterCell(request:{cameras?:string[];observe?:ObservationRequest},exec:any) {
  const content:any[]=[];
  const terminal=this.evidence.episode.ended;
  content.push({type:'text',text:JSON.stringify({end_step:this.evidence.step,termination:this.evidence.episode.termination})});
  if(terminal||exec.signal?.aborted){
   content.push({type:'text',text:JSON.stringify({post_cell_evidence:'skipped',reason:terminal?'episode_ended':'cancelled'})});
   return content;
  }
  if(request.observe!==undefined){
   try {content.push(...this.presentation.render(await this.observe(request.observe,exec)));}
   catch(error){content.push({type:'text',text:JSON.stringify({observation_error:executionError(error)})});}
  }
  if(request.cameras!==undefined){
   try {
    const snapshots=[this.evidence.snapshot(this.evidence.step,cameraNames(request.cameras))];
    content.push(...this.presentation.render({snapshots,images:await this.presentation.pictures(snapshots)}));
   }catch(error){content.push({type:'text',text:JSON.stringify({image_error:executionError(error)})});}
  }
  return content;
 }
 async analyze(query:JevQuery,exec:any) {
  const {record,error}=await this.consult(query,exec,this.transitions.association());
  if(error!==undefined)throw error;
  if(record.status!=='returned')throw new ExecutionFault(record.error!);
  return record.result;
 }
 async observe(request:ObservationRequest,exec:any) {
  const prepared=await this.transitions.prepare(request);
  const basis=prepared.basis;
  let observation:any,reused=false;
  if(prepared.cached){observation=prepared.cached;reused=true;}
  else{
   const association={transition_id:prepared.record.id,revision:prepared.record.revision};
   let consultation;
   if(!prepared.query){
    consultation=this.evidence.beginConsultation(null,exec.callId,association);
    consultation.status='unavailable';consultation.error=executionError(fault('watch_unavailable','No watch is registered; Astra can revise the description or use independent tools.'));
   }else{
    consultation=(await this.consult(prepared.query,exec,association)).record;
   }
   observation=this.transitions.observe(prepared,consultation.consultation_id);
  }
  const inputLimited=['consultation_body_limit','consultation_context_limit'].includes(observation.consultation.error?.code);
  const snapshots=inputLimited?[]:this.evidence.snapshots(prepared.frames);
  const images=inputLimited?[]:await this.presentation.pictures(snapshots);
  return {transition:{id:prepared.record.id,revision:prepared.record.revision},receipts:prepared.receipts.map(receiptFacts),window_receipt_ids:prepared.windowReceipts.map(row=>row.receipt_id),coverage:prepared.coverage,historical_evidence:prepared.history,basis_evidence:basis,observation,reused,snapshots,images,
   ...(inputLimited?{image_delivery:'Original frames were not attached because the consultation exceeded an input limit. Frame references and execution records are retained.'}:{}),
   scope:{receipt_revision:prepared.record.revision,observation_step:prepared.current,returned_step:this.evidence.step,in_flight_action:Boolean(this.evidence.episode.pending)},
   instruction:'Compare original execution feedback and visual advice with your hypothesis. You decide whether to continue, revise, gather evidence or stop. Returned calls do not certify intended effects; old answers do not prove current state. No next action has been selected.'};
 }
}
