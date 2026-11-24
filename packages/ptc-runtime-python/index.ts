import {programScope,executionError,fault} from '../../src/runtime/execution.ts';
import { spawn, type ChildProcess } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import type { Writable } from 'node:stream';
import { PtcRuntime } from '@deepseek-ai/dsh-ptc-runtime';
import type { PtcRunRequest, PtcRunSpec, PtcRunResult } from '@deepseek-ai/dsh-ptc-runtime';
import type { Context } from '@deepseek-ai/cordis';

export type PythonLaunch = {executable:string;arguments:string[];description:string};

type Active = { id: number; spec: PtcRunSpec; deadline: number; controller: AbortController; settle: (result: PtcRunResult) => void };
type Worker = { child: ChildProcess; pipe: Writable; active?: Active; serial: number; closed: Promise<void>; closing?: Promise<void> };

export default class PythonRuntime extends PtcRuntime {
  language = 'python';
  isolation = 'process';
  workers = new Map<object, Worker>();
  constructor(ctx: Context, public config: { python: string; cwd: string; timeoutMs: number; cpuSeconds: number; cpuThreads: number; sandboxConfig?: string; launch?: PythonLaunch; robotTask?: string }) {
    super(ctx);
    ctx.effect(() => async () => { await Promise.all([...this.workers.keys()].map(owner => this.release(owner))); }, 'Python runtime processes');
  }
  get programFormat(): 'repl' { return 'repl'; }
  get timeout() { return { defaultMs: this.config.timeoutMs, maxMs: this.config.timeoutMs }; }
  get cellSecondsRemaining() {
    const active = [...this.workers.values()].find(worker => worker.active)?.active;
    return active ? Math.max(0, (active.deadline - performance.now()) / 1000) : null;
  }
  get executionInstructions() {
    return 'Run an episode-local conditional Python policy over robo. Persistent variables and functions survive segments. continue_with ends the current segment and executes caller-authored next code without another Astra request; handoff ends it and requests a model decision with dynamic post-segment evidence. Every segment consumes a cell and keeps its deadline. Normal return also returns to Astra. Exceptions or cancellation stop continuation; physical effects survive. Jev runs only after Python or through direct read-only tools, never as an autonomous action selector. Compose Effect Thread contracts over manipulation skill library operations; retain their actual results and local recovery, while Astra chooses goals, interprets effects and changes methods. Await all operations and do not leave background tasks. Print selected facts; full intermediate output is retained. show/display deliver images at segment end. Do not access hidden state, other files, processes or networks.';
  }
  resolve(request: PtcRunRequest): PtcRunSpec {
    if (request.timeoutMs !== undefined && (request.timeoutMs === null || request.timeoutMs <= 0 || request.timeoutMs > this.config.timeoutMs)) throw new Error('Invalid cell timeout');
    return { ...request, cwd: request.cwd ?? this.config.cwd, timeoutMs: request.timeoutMs ?? this.config.timeoutMs } as PtcRunSpec;
  }
  async release(owner: object) {
    const worker = this.workers.get(owner);
    if (!worker) return;
    worker.active?.controller.abort(fault('worker_released','Python worker released; physical effects remain'));
    worker.closing ??= (async () => {
      if (worker.child.pid !== undefined && worker.child.exitCode === null && worker.child.signalCode === null) {
        process.kill(-worker.child.pid!, 'SIGTERM');
        const timer = setTimeout(() => { if (worker.child.pid !== undefined && worker.child.exitCode === null && worker.child.signalCode === null) process.kill(-worker.child.pid!, 'SIGKILL'); }, 2000);
        await worker.closed;
        clearTimeout(timer);
      }
      if (this.workers.get(owner) === worker) this.workers.delete(owner);
    })();
    await worker.closing;
  }
  create(owner: object): Worker {
    const workerPath = fileURLToPath(new URL('./worker.py', import.meta.url));
    let executable: string;
    let arguments_: string[];
    if (this.config.launch) {
      executable = this.config.launch.executable;
      arguments_ = [...this.config.launch.arguments, workerPath];
    } else {
      if (!this.config.sandboxConfig) throw new Error('Sandbox configuration is required without an explicit platform launcher');
      const system = JSON.parse(readFileSync(this.config.sandboxConfig, 'utf8'));
      const packagePath = fileURLToPath(new URL('.', import.meta.url));
      executable = 'bwrap';
      arguments_ = ['--die-with-parent','--new-session','--unshare-all',
        '--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64',
        '--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/cap-site',
        '--ro-bind',system.base,system.base,'--tmpfs',system.base+'/lib/python3.11/site-packages',
        '--ro-bind',packagePath,packagePath,'--bind',this.config.cwd,this.config.cwd,'--chdir',this.config.cwd];
      for (const [name, source] of Object.entries(system.mounts)) arguments_.push('--ro-bind',source as string,'/cap-site/'+name);
      arguments_.push(system.python,'-S','-u',workerPath);
    }
    const child = spawn(executable, arguments_, {
      cwd: this.config.cwd, detached: true,
      env: { PATH: process.env.PATH, OPENBLAS_NUM_THREADS: String(this.config.cpuThreads), OMP_NUM_THREADS: String(this.config.cpuThreads), EVO_PTC_CPU_SECONDS: String(this.config.cpuSeconds), PYTHONNOUSERSITE: '1' },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    const pipe = child.stdin!;
    const worker: Worker = { child, pipe, serial: 0, closed: new Promise(resolve => child.once('close', () => resolve())) };
    const fail=(kind:'worker-exit'|'protocol',error:unknown)=>{
      worker.active?.controller.abort(error);
      worker.active?.settle({logs:[],error:{kind,message:JSON.stringify(executionError(error))}});
      if(this.workers.get(owner)===worker)void this.release(owner);
    };
    pipe.on('error', error => fail('worker-exit',error));
    let stderr = '';
    child.stderr!.on('data', chunk => { stderr = (stderr + chunk).slice(-8000); });
    child.once('error', error => fail('worker-exit',error));
    child.once('close', (code, signal) => {
      if (this.workers.get(owner) === worker) this.workers.delete(owner);
      fail('worker-exit',fault('worker_exit',`Python exited ${code}/${signal}; namespace lost. ${stderr}`));
    });
    createInterface({ input: child.stdout! }).on('line', line => {
      void Promise.resolve().then(() => this.frame(worker, JSON.parse(line))).catch(error => {
        fail('protocol',error);
      });
    });
    this.workers.set(owner, worker);
    return worker;
  }
  async frame(worker: Worker, frame: any) {
    const active = worker.active;
    if (!active && worker.closing) return;
    if (!active || frame.cell !== active.id) throw new Error('Unexpected Python cell response');
    if (frame.type === 'done') {
      active.settle({ logs: [frame.logs], ...(frame.error ? { error: frame.error } : { value: frame.value }) });
    } else if (frame.type === 'call') {
      const namespace = active.spec.bindings.find(binding => binding.global === frame.global);
      const fn = namespace?.functions[frame.name];
      let reply;
      try {
        if (!fn) throw new Error('Unknown Python tool binding');
        const value:any=await programScope.run(active.controller.signal,()=>fn(frame.args));
        reply=value?.execution_error?{ok:false,error:value.execution_error}:{ok:true,value};
      } catch (error) {
        reply = { ok: false, error: executionError(error) };
      }
      if (worker.active === active) worker.pipe.write(JSON.stringify({ type: 'reply', id: frame.id, ...reply }) + '\n');
    } else throw new Error('Unknown Python response');
  }
  async run(spec: PtcRunSpec): Promise<PtcRunResult> {
    const owner = spec.stateOwner ?? {};
    await this.workers.get(owner)?.closing;
    const worker = this.workers.get(owner) ?? this.create(owner);
    if (worker.active) throw new Error('Concurrent cells on one Python owner');
    const id = ++worker.serial;
    let timer: ReturnType<typeof setTimeout>;
    let abort: () => void;
    const result = await new Promise<PtcRunResult>(resolve => {
      let settled=false;
      const controller=new AbortController();
      const settle = (value: PtcRunResult) => { if(settled)return;settled=true;clearTimeout(timer); spec.signal?.removeEventListener('abort', abort); worker.active = undefined; resolve(value); };
      worker.active = { id, spec, controller, deadline: performance.now() + spec.timeoutMs!, settle };
      const stop=(kind:'abort'|'timeout',code:string,message:string)=>{
        controller.abort(fault(code,message));
        const closing=this.release(owner);
        settle({logs:[],error:{kind,message:JSON.stringify(executionError(controller.signal.reason))}});
        void closing;
      };
      abort=()=>stop('abort','cell_cancelled','Cell cancelled; namespace lost; physical effects remain');
      timer=setTimeout(()=>stop('timeout','cell_deadline','Cell deadline; namespace lost; physical effects remain'),spec.timeoutMs!);
      if (spec.signal?.aborted) { abort(); return; }
      spec.signal?.addEventListener('abort', abort, { once: true });
      worker.pipe.write(JSON.stringify({ type: 'run', cell: id, program: spec.program, cwd: spec.cwd,
        robotTask: this.config.robotTask,
        namespaces: spec.bindings.map(binding => ({ global: binding.global, names: Object.keys(binding.functions), errorClass: binding.errorClass })) }) + '\n');
    });
    if (!spec.stateOwner) await this.release(owner);
    return result;
  }
}
