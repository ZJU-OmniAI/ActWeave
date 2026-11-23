import type {Register} from '../episode/execution.ts';
import {cameraNames,publicCameras,type EpisodeEvidence} from '../episode/evidence.ts';
import type {AstraPresentation} from '../agent/presentation.ts';
import type {TransitionStore} from '../agent/transitions.ts';
import {invocationScope} from '../runtime/execution.ts';

export function registerRobotCapabilities(tool:Register,evidence:EpisodeEvidence,presentation:AstraPresentation,budgetSnapshot:()=>Promise<any>,transitions:TransitionStore,seconds:number) {
 const camera={type:'string',enum:publicCameras,required:true};
 const queryMethods=['skills','open_library','inspect','library_value','read_value','native_query'];
 const actionMethods=['native_execute','joint_action','perform'];
 const association=(args:any)=>args.method==='perform'?transitions.operation(args.arguments.operation).association:transitions.association();
 const canonical=(args:any)=>({tool:args.method,arguments:args.arguments});
 const invoke=async(args:any,exec:any)=>{
  const selected=association(args);
  const parameters=args.method==='perform'?{...args.arguments,contract:transitions.operation(args.arguments.operation).contract}:args.arguments;
  const remaining=evidence.raw().step_limit-evidence.step;
  const maxActions=queryMethods.includes(args.method)?0:args.method==='perform'?parameters.contract.max_actions:parameters.max_actions??remaining;
  if(!Number.isInteger(maxActions)||maxActions<0)throw new Error('Nonnegative action allowance required');
  const receipt=invocationScope.getStore()?.receipt_id??null;
  const result=await evidence.robot.backend.call(args.method,parameters,{signal:exec.signal,seconds,maxActions,association:selected,
   event:event=>evidence.operationEvent(event,receipt)});
  return result;
 };
 tool('robot_query','Read or plan through the operation backend. No physical actions. Use the documented robo methods.',{
  method:{type:'string',enum:queryMethods,required:true},arguments:{type:'object',additionalProperties:true,required:true}
 },invoke,undefined,{kind:'measurement',canonical});
 tool('robot_execute','Execute a bounded physical operation through the single operation backend. Returns measured progress and effect evidence; native success is separate.',{
  method:{type:'string',enum:actionMethods,required:true},arguments:{type:'object',additionalProperties:true,required:true}
 },invoke,undefined,{kind:'motion',association,canonical});
 tool('budget','Read actual remaining execution allowances without stepping physics.',{},budgetSnapshot);
 tool('observation','Read a public robot state at an existing step or -1 for current.',{step:{type:'integer'}},(a:any)=>evidence.state(a.step??-1));
 tool('image','Read original RGB PNG data without displaying it.',{camera,step:{type:'integer'}},(a:any)=>{cameraNames([a.camera]);return evidence.image(a.camera,a.step??-1);});
 tool('camera','Read public camera calibration at an existing step. Camera-to-world transform, forward -z, pixels [row,col].',{camera,step:{type:'integer'}},(a:any)=>evidence.calibration(a.camera,a.step??-1));
 tool('show','Display an original public RGB image.',{camera,step:{type:'integer'}},(a:any)=>{cameraNames([a.camera]);return presentation.show(a.camera,a.step??-1);},
  (v:any)=>[{type:'text',text:`Original ${v.camera} at step ${v.step}`},{type:'image',attachment:v.attachment}]);
 tool('display_image','Display a program-produced PNG image.',{png_base64:{type:'string',required:true}},(a:any)=>presentation.display(a.png_base64),(v:any)=>[{type:'image',attachment:v.attachment}]);
 tool('finish','Stop the policy with failure or stuck, without movement. Native success ends automatically.',{
  status:{type:'string',enum:['failure','stuck'],required:true},summary:{type:'string',required:true}
 },(a:any)=>{evidence.episode.finish('astra',a.status+': '+a.summary);return {finished:true};});
}
