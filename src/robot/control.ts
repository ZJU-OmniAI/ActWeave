import type {Episode} from '../bridge/episode.ts';
import type {OperationBackend} from '../operations/backend.ts';
import {apply,angles,mul,quatPose,sub} from './math.ts';

export class Robot {
 constructor(readonly episode:Episode,readonly backend:OperationBackend) {}
 get offset(){return this.backend.metadata.offset as number;}
 get ranges(){return this.backend.metadata.planning_joint_ranges_rad as number[][];}
 publicState(step=-1) {
  const observation=this.episode.read(step),arms:any={};
  for(const side of ['left','right']){
   const raw=observation.state,values=raw[side+'_ee_pose'],frame=quatPose(values),[pitch,yaw,roll]=angles(frame);
   arms[side]={joints:raw[side+'_arm_joint_state'],tcp_pos:apply(frame,[this.offset,0,0]),eef_pos:values.slice(0,3),eef_quat:values.slice(3),
    pitch,yaw,roll,gripper:raw[side+'_ee_joint_state'][0],requested_opening:step<0||step===this.episode.read().step?(this.episode.lastAction?.[side+'_ee_joint_state'][0]??raw[side+'_ee_joint_state'][0]):null};
  }
  return {step:observation.step,step_limit:observation.step_limit,task:observation.instruction,truncated:observation.step>=observation.step_limit,ended:this.episode.ended,...arms};
 }
 calibration(camera:string,step=-1) {
  if(!['cam_head','cam_left_wrist','cam_right_wrist'].includes(camera))throw new Error('Unknown public camera');
  const observation=this.episode.read(step),metadata=this.backend.metadata,head=camera==='cam_head';
  const sensor=metadata.sensors[head?'head_sensor':'wrist_sensor'],side=camera==='cam_left_wrist'?'left':'right';
  const frame=head?metadata.head_pose:mul(quatPose(observation.state[side+'_ee_pose']),metadata.wrist_mounts[side]);
  const [width,height]=sensor.resolution,focal=width*sensor.focal_length/sensor.horizontal_aperture;
  return {camera,step:observation.step,shape:[height,width,3],intrinsic_matrix:[[focal,0,width/2],[0,focal,height/2],[0,0,1]],extrinsic_matrix:frame};
 }
 motionFeedback(before:ReturnType<Robot['publicState']>,callerMaxSteps:number|undefined,reason:string|null) {
  const state=this.publicState(),command=this.episode.lastAction;
  const arms=Object.fromEntries(['left','right'].map(side=>{
   const measured=state[side],target=command?.[side+'_arm_joint_state']??measured.joints,error=sub(target,measured.joints);
   return [side,{tcp_start_m:before[side].tcp_pos,tcp_end_m:measured.tcp_pos,tcp_delta_m:sub(measured.tcp_pos,before[side].tcp_pos),
    measured_joints_rad:measured.joints,commanded_joints_rad:target,joint_error_rad:error,max_joint_error_rad:Math.max(...error.map(Math.abs))}];
  }));
  return {start_step:before.step,end_step:state.step,executed_steps:state.step-before.step,caller_max_steps:callerMaxSteps??null,
   native_steps_remaining:Math.max(0,state.step_limit-state.step),limit_kind:['native_action_limit','caller_max_steps','operation_action_limit'].includes(reason??'')?reason:null,arms};
 }
}
