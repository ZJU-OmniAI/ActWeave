import {ReasoningEffortId} from '@deepseek-ai/dsh-llm';
import type {AgentRuntime,UpstreamBudget} from '../runtime/agent.ts';

export function agentRuntime(config:any):AgentRuntime {
 return {
  policyPython:config.policyPython,sandboxConfig:config.sandboxConfig,ptcThreads:config.cpu.ptc_threads,
  model:config.model,reasoningEffort:ReasoningEffortId(config.reasoningEffort),maxTokens:config.maxTokens,maxRequests:config.maxRequests,maxCells:config.maxCells,maxNudges:config.maxNudges,
  cellSeconds:config.cellSeconds,ptcCpuSeconds:config.ptcCpuSeconds,apiRequestSeconds:config.apiRequestSeconds,
  jev:config.jev?{model:config.jev.model,endpoint:config.jev.endpoint,requestSeconds:config.jev.requestSeconds,apiKeyEnv:'JEV_API_KEY'}:null,
  readUpstreamBudget:async():Promise<UpstreamBudget>=>({model_usage:null,upstream_attempts_used:null,upstream_attempts_recorded_at:null,upstream_attempts_note:'Provider-level usage is not supplied by the standalone runtime.',jev_requests_used:null,jev_upstream_attempts_used:null})
 };
}
