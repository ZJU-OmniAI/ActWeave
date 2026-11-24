import type {Register} from '../episode/execution.ts';
import {cameraNames,publicCameras,type EpisodeEvidence} from '../episode/evidence.ts';
import type {TransitionStore} from './transitions.ts';
import type {AstraPresentation} from './presentation.ts';
import type {ObservationCoordinator} from './observation.ts';
import {observationParameters,postEvidenceParameters} from '../tools/consultation.mjs';

export function registerDecisionTools(tool:Register,evidence:EpisodeEvidence,transitions:TransitionStore,presentation:AstraPresentation,observer:ObservationCoordinator,jevEnabled:boolean) {
 const id={type:'string',required:true};
 const camera={type:'string',enum:publicCameras,required:true};
 const cameras={type:'array',items:{type:'string',enum:publicCameras}};
 tool('program_boundary','Record the caller-selected Python segment boundary. Invoked by robo.continue_with or robo.handoff, which immediately end the segment. progress and facts are caller-authored assertions. No physical decision is inferred.',{
  kind:{type:'string',enum:['continue','decision'],required:true},progress:{type:'object',additionalProperties:true,required:true},facts:{type:'object',additionalProperties:true,required:true},
  operation:{type:'object',additionalProperties:true},code:{type:'string'},description:{type:'string'},question:{type:'string'},after:{type:'object',additionalProperties:false,properties:postEvidenceParameters}
 },(a:any)=>{
  const nonempty=(value:any)=>typeof value==='string'&&Boolean(value.trim());
  if(a.kind==='continue'){
   if(!nonempty(a.code)||!nonempty(a.description)||a.question!==undefined||a.after!==undefined)throw new Error('continue requires code/description and cannot request a decision or observation');
  }else if(!nonempty(a.question)||a.code!==undefined||a.description!==undefined)throw new Error('decision requires question and cannot continue code');
  if(a.after?.cameras!==undefined)cameraNames(a.after.cameras);
  if(a.after?.observe!==undefined&&!nonempty(a.after.observe.id))throw new Error('observe.id requires an operation id');
  return evidence.programBoundary(a,a.operation?transitions.operation(a.operation).association:transitions.association());
 });
 if(jevEnabled)tool('jev_analyze','Read-only Jev consultation on selected public frames, states and executed actions. Call this tool directly, outside run_code; it is unavailable inside Python. Complete answers enter Astra context before its next decision. decision names the pending choice; questions identify individual observable facts with distinct criteria including unknown. Caller context and criteria are hypotheses. Returns native Choice distributions, caller-authored criterion text, and an independent frame-relevance Choice. Unknown answers also include an independent observation_gap Choice and, when applicable, a suggested kind of observation. This is advice, not verified state. No physics, automatic observation, recovery or action gate. long_context=true explicitly requests 262k context (slower, lower accuracy); default false. Errors preserve original status/body and input scope.',{
  questions:{type:'object',required:true,additionalProperties:true,description:'Nonempty map: {"object_state":{"instructions":"Is the named object retained at the selected step?","criteria":{"retained":"The object is visibly between the fingers.","free":"The object is visibly separate.","unknown":"Evidence does not resolve retention."}}}. The map key is the identifier; each value needs instructions and criteria, not question/choices. Use 2-255 nonempty option descriptions including unknown; IDs start with a letter and use letters/digits/underscores, excluding the evidence_ prefix.'},
  frames:{type:'array',required:true,items:{type:'object',additionalProperties:false,properties:{step:{type:'integer',required:true},camera}}},
  action_range:{type:'array',items:{type:'integer'}},context:{type:'string'},decision:{type:'string'},long_context:{type:'boolean'}
 },(a:any,e:any)=>observer.analyze(a,e));
 tool('episode_snapshot','Read one immutable public step: original camera images, calibration and robot state. Direct calls display images by default. display=false returns PNG data without model images, for Python computation. Does not advance physics.',{step:{type:'integer'},cameras,display:{type:'boolean'}},async(a:any)=>{
  const snapshots=[evidence.snapshot(a.step??-1,cameraNames(a.cameras??publicCameras))];
  return {snapshots,images:a.display===false?[]:await presentation.pictures(snapshots),source:'Public observations and calibration at the same recorded step; no object truth'};
 },presentation.render);
 tool('operation_record','Create or revise an executable Effect Thread over a manipulation skill library call. Astra selects objects, arguments, goals and order.',{
  id,library:{type:'string',required:true},function:{type:'string',required:true},arguments:{type:'object',additionalProperties:true,required:true},
  objects:{type:'object',additionalProperties:true,required:true},basis:{type:'string',required:true},goal:{type:'string',required:true},expected:{type:'string',required:true},
  preserve:{type:'array',items:{type:'string'},required:true},anchors:{type:'array',items:{type:'object',additionalProperties:true},required:true},
  constraints:{type:'object',additionalProperties:true,required:true},max_actions:{type:'integer',required:true},
  watch:{type:'object',additionalProperties:true},depends_on:{type:'array',items:{type:'object',additionalProperties:true}}
 },async(a:any,e:any)=>{
  if(!Number.isInteger(a.max_actions)||a.max_actions<1)throw new Error('max_actions must be positive');
  for(const key of ['id','library','function','basis','goal','expected'])if(typeof a[key]!=='string'||!a[key].trim())throw new Error(key+' must be nonempty');
  const contract={library:a.library,function:a.function,arguments:a.arguments,constraints:a.constraints,max_actions:a.max_actions};
  await evidence.robot.backend.call('validate_contract',{contract},{signal:e.signal,seconds:30,maxActions:0,association:null,event:event=>evidence.operationEvent(event,null)});
  const description={objects:a.objects,anchors:a.anchors,basis:a.basis,goal_delta:a.goal,expected_delta:a.expected,
   preserve:a.preserve,contract,...(a.watch?{watch:a.watch}:{}),...(a.depends_on?{depends_on:a.depends_on}:{})};
  const {record}=transitions.record(a.id,description,false);
  return {id:record.id,revision:record.revision};
 });
 tool('transition_record','Record the working hypothesis for a cross-turn operation, or replace it when your method or assumptions change. Each description update starts a new revision and phase at the current step. objects map instance names to descriptions; basis, goal_delta, expected_delta, preserve[] and anchors[{step,camera}] are required; decision is optional. Optional basis_receipts references existing measurement/execution receipts. Optional target_anchors defaults to the first anchors and persists unless explicitly replaced; [] clears it. Optional depends_on=[{id,revision?}] pins an existing operation revision and includes its historical evidence. Optional watch={questions,cameras?,long_context}; questions use Jev instructions/criteria with unknown. active=true associates subsequent physical calls; active=false removes this association only if this id is active. No stage inference, automatic consultation, action or gate.',{
  id,description:{type:'object',additionalProperties:true},active:{type:'boolean'}
 },(a:any)=>{if(a.description?.contract!==undefined)throw new Error('Use operation() to create or revise an executable contract');return transitions.record(a.id,a.description,a.active);});
 tool('transition_read','Read original transition revisions, physical call receipts and observation results, retained across Python restarts. Omit id to list records and read episode-level evidence, including calls made without active transitions. In that mode after_observation selects consultation ids. Default revision is current; older revisions and optional after_receipt/after_observation cursors are explicit. This is recorded evidence, not current physical truth.',{
  id:{type:'string'},revision:{type:'integer'},after_receipt:{type:'integer'},after_observation:{type:'integer'}
 },(a:any)=>transitions.read(a.id,a.revision,a.after_receipt,a.after_observation));
 tool('transition_observe','Read-only observation using the named watch. The same request object can be passed as run_code after.observe. Omit evidence for automatic event/history sampling using watch.cameras; explicit anchors and historical source frames keep their original views. Supply evidence={frames:[{step,camera}],action_range:[start,end]} for exactly those images and executed actions, without automatic additions. Both fields are required; frames must be nonempty, start >= 0, end may be -1 for the step at invocation, and actions use [start,end). Frame step -1 also resolves at invocation. Historical advice labels supplied and omitted source images. Exact observations do not advance the automatic window. Returns source-linked evidence, coverage and complete advice or structured consultation error. Identical successful requests are explicitly reused. No automatic polling, retry, context escalation, physical decision or recovery. long_context is explicit.',observationParameters,
 (a:any,e:any)=>observer.observe(a,e),presentation.render);
}
