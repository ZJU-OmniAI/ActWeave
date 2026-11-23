import type {Receipt} from '../episode/evidence.ts';
import type {TransitionDescription} from './transitions.ts';

const pick=(value:any,keys:string[])=>Object.fromEntries(keys.filter(key=>value[key]!==undefined).map(key=>[key,value[key]]));

export function capabilityIssue(value:any):boolean {
 if(value===false||value===null)return true;
 if(!value||typeof value!=='object')return false;
 if(value.found===false||value.reached===false||(value.blocked===true||typeof value.blocked==='string'&&value.blocked.length>0)||value.ik_error||value.error||value.reason&&value.reason!=='requested_steps')return true;
 if(value.effect?.status==='unknown'||value.effect?.status==='contradicted')return true;
 return ['result','value'].some(key=>Object.hasOwn(value,key)&&capabilityIssue(value[key]));
}

export function operationFacts(row:any) {
 const base=pick(row,['event_id','receipt_id','kind','step','association']);
 if(row.kind==='receipt')return {...base,value:{...pick(row.value,['call_id','start_step','end_step']),result:pick(row.value.result,['reason','error','reached','ik_error','blocked','holding','found','steps','steps_used','final_xyz','final_dist_m','dist_to_target_m','orientation_error_deg','position_error_m','angle_error_deg','actual_pose','opening','width_m','stable','truncated'])}};
 return {...base,value:row.value};
}

export function receiptFacts(receipt:Receipt) {
 const {receipt_id,kind,tool,status,start_step,end_step,evidence_steps}=receipt;
 const facts:any={receipt_id,kind,tool,status,start_step,end_step,evidence_steps};
 facts.request=pick(receipt.arguments,['library','function','arguments','arm','operation','camera','xyz','pose','pitch','yaw','roll','path','gripper','opening','steps','max_actions','row','col','z','support_z','prompt','view_prompts','region_index']);
 if(receipt.result!==undefined){
  const result=receipt.result;
  facts.result=pick(result,['result','value','ref','source_native_step','returned_at_native_step','read_native_step','native_step','execution','measurement','effect','progress','decision_request','found','camera','step','state_step','center_xyz','xyz','top_z','height_m','length_m','width_m','grasp_yaw','geometry','surface','note','views','arm','target_xyz','final_xyz','reached','reason','ik_error','blocked','holding','steps','steps_used','position_error_m','dist_to_target_m','orientation_error_deg','rotation_error_rad','path_complete','waypoints_completed','commanded','opening','stable','plan_id','stages_completed','stages_remaining','stage_results','arms']);
  if(result.ik)facts.result.ik=pick(result.ik,['reached','message','position_error_m','rotation_error_rad']);
  if(result.motion_feedback){
   facts.execution=pick(result.motion_feedback,['executed_steps','caller_max_steps','native_steps_remaining','limit_kind']);
   facts.execution.arms=Object.fromEntries(Object.entries(result.motion_feedback.arms).map(([side,arm]:[string,any])=>[side,pick(arm,['tcp_start_m','tcp_end_m'])]));
  }
 }
 if(receipt.error!==undefined)facts.error=receipt.error;
 facts.execution_outcome=receipt.execution;
 facts.evidence_status=receipt.evidence_status;
 return facts;
}

export function watchContext(
 record:{id:string;revision:number;phase_step:number;description:TransitionDescription},
 roles:{identity_anchors:any;target_anchors:any;phase_step:number;window_start:number;window_end:number;current_step:number},
 executions:Receipt[],basis:Receipt[],previousJudgment:any,packet?:{coverage:any;historical_evidence:any[];operation_events?:any[]},
) {
 const {watch,anchors,target_anchors,depends_on,basis_receipts,decision,...intent}=record.description;
 const receipts=[...new Map([...executions,...basis].map(row=>[row.receipt_id,row])).values()];
 return JSON.stringify({
  source:'Astra-authored hypotheses, not observed truth',
  transition:{id:record.id,revision:record.revision,description:intent},
  evidence_roles:roles,
  receipt_evidence:{
   scope:'Fact projection, not complete receipts: targets, outcome, actual step ranges, TCP endpoints and scalar geometry. Receipts overlapping the selected window retain their full call boundaries; basis receipts are dated historical facts. They do not expand state.action_range. Solver plans, per-call joint arrays, masks, pixel clouds and camera matrices are not included here. Only selected command steps are in state.actions; only selected-frame robot states are in state.public_states. Full receipts, snapshots and original errors remain available to Astra through transition_read. A returned call or gripper opening does not certify an object effect.',
   execution_receipt_ids:executions.map(row=>row.receipt_id),basis_receipt_ids:basis.map(row=>row.receipt_id),receipts:receipts.map(receiptFacts),
  },
  previous_judgment:previousJudgment,
  ...(packet??{}),
  observer_instructions:'Compare the named instance and reference only in the supplied frames at their labelled steps. Anchor supplied flags and historical supplied_frames/omitted_frames distinguish images in this request from references whose images are unavailable. Earlier answers are historical advice, not replacements for omitted images or proof of current retention or support. Camera motion is not object motion. Caller goals and expectations are hypotheses. Distinguish changed, maintained, contradicted and unobservable relations using the caller choices; do not infer task completion or an action permit. Each question is independent. A missing alternative or ambiguous identity calls for unknown. Execute no actions and prescribe no phase transition.',
 });
}
