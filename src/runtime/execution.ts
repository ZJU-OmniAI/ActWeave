import {AsyncLocalStorage} from 'node:async_hooks';

export type ExecutionError = {native_action?:{id:number|null;state:string;source_step:number|null;confirmed_step:number|null};type:string;code:string;message:string;cause?:ExecutionError;receipt_id?:number;motion?:unknown;consultation?:{tool:string;request_id:string|null;status:number;upstream_response:string;input:unknown}};
export type NativeAction = {
 id:number;receipt_id:number|null;source_step:number;confirmed_step:number|null;
 state:'queued'|'dispatched'|'acknowledged'|'cancelled'|'unconfirmed';
 command:Record<string,number[]>;cancel_reason?:ExecutionError;
};
export type ExecutionOutcome = {
 progress:'none'|'partial'|'complete'|'unknown';reason:string|null;
 confirmed_steps:number;unconfirmed_actions:number[];last_confirmed_step:number;
};
export type EpisodeTermination = {source:'astra'|'official'|'runtime';reason:string;step:number|null;error?:ExecutionError};
export type Invocation = {receipt_id:number;actions:NativeAction[];signal:AbortSignal};
export const invocationScope=new AsyncLocalStorage<Invocation>();
export const programScope=new AsyncLocalStorage<AbortSignal>();

export class ExecutionFault extends Error {
 constructor(public detail:ExecutionError,options?:ErrorOptions) {
  super(detail.message,options);this.name='ExecutionFault';
 }
}
export function fault(code:string,message:string) {
 return new ExecutionFault({type:'ExecutionFault',code,message});
}
export function executionError(error:unknown):ExecutionError {
 if(error instanceof ExecutionFault)return error.detail;
 if(error instanceof Error)return {type:error.name,code:error.name==='AbortError'?'cancelled':'runtime_error',message:error.message,...(error.cause===undefined?{}:{cause:executionError(error.cause)})};
 return {type:typeof error,code:'runtime_error',message:String(error)};
}
export function executionOutcome(actions:NativeAction[],start:number,completed:boolean,reason:string|null):ExecutionOutcome {
 const confirmed=actions.filter(action=>action.state==='acknowledged');
 const unknown=actions.filter(action=>action.state==='dispatched'||action.state==='unconfirmed');
 return {progress:unknown.length?'unknown':completed?'complete':confirmed.length?'partial':'none',reason,
  confirmed_steps:confirmed.length,unconfirmed_actions:unknown.map(action=>action.id),
  last_confirmed_step:confirmed.at(-1)?.confirmed_step??start};
}
