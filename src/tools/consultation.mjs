import Tools,{defineTool} from '@deepseek-ai/dsh-tools';

const directOnly=new Set(['jev_analyze','transition_observe']);
const direct=new Set([...directOnly,'transition_read','episode_snapshot']);

export const observationParameters={
 id:{type:'string',required:true},
 evidence:{type:'object',additionalProperties:false,properties:{
  frames:{type:'array',required:true,items:{type:'object',additionalProperties:false,properties:{step:{type:'integer',required:true},camera:{type:'string',enum:['cam_head','cam_left_wrist','cam_right_wrist'],required:true}}}},
  action_range:{type:'array',required:true,items:{type:'integer'}},
 }},
 long_context:{type:'boolean'},
};
export const postEvidenceParameters={
 cameras:{type:'array',items:{type:'string',enum:['cam_head','cam_left_wrist','cam_right_wrist']}},
 observe:{type:'object',additionalProperties:false,properties:observationParameters},
};

export default class ConsultationTools extends Tools {
 afterCell;
 beginSegment;
 endSegment;
 composedTransport;
 requirePtcTransport() {
  if(this.composedTransport)return this.composedTransport;
  const base=super.requirePtcTransport();
  const declaration=defineTool({name:'cell_evidence',description:'Caller-selected post-cell evidence',parameters:{
   after:{type:'object',additionalProperties:false,properties:postEvidenceParameters}
  },output:{schema:{type:'json'},render:()=>[]},execute:args=>{
   const request=args.after;
   if(request?.cameras!==undefined&&(!request.cameras.length||new Set(request.cameras).size!==request.cameras.length))throw new Error('after.cameras requires distinct camera names');
   if(request?.observe!==undefined&&!request.observe.id.trim())throw new Error('after.observe.id requires an operation id');
   return args;
  }});
  const owner=this;
  this.composedTransport={...base,
   get description(){return base.description;},
   get parameters(){return {...base.parameters,properties:{...base.parameters.properties,...declaration.parameters.properties}};},
   output:{schema:{type:'object'},render:(args,value)=>[
    ...(value.program_error?[{type:'text',text:JSON.stringify({program_error:value.program_error})}]:base.output.render(args,value.program)),
    ...(value.evidence_content??[])
   ]},
   async execute(args,exec) {
    const {after,...programArgs}=args;
    await declaration.execute(after===undefined?{}:{after},exec);
    if(after!==undefined&&!owner.afterCell)throw new Error('Post-cell evidence handler is unavailable');
    let program,program_error,boundary,index=0,current=programArgs;
    while(true){
     const callId=index===0?exec.callId:`${exec.callId}:segment:${index}`;
     const segmentExec={...exec,callId,rootCallId:callId};
     await owner.beginSegment(current,callId,exec.callId,index);
     try {program=await base.execute(current,segmentExec);}
     catch(error){program_error={type:error.name??'Error',message:String(error.message??error)};}
     boundary=await owner.endSegment(callId,program,program_error);
     if(program_error||boundary?.kind!=='continue'||exec.signal?.aborted)break;
     current={...programArgs,code:boundary.code,description:boundary.description};
     program=undefined;index++;
    }
    const requested=boundary?.kind==='decision'?boundary.after:after;
    const evidence_content=requested===undefined?[]:await owner.afterCell(requested,exec);
    return {...(program===undefined?{}:{program}),...(program_error===undefined?{}:{program_error}),segments:index+1,evidence_content};
   }
  };
  return this.composedTransport;
 }
 wireSchemas(scope) {
  const presentation=super.wireSchemas(scope);
  for(const consultation of super.schemas(scope).filter(tool=>direct.has(tool.name)))if(!presentation.knownNames.includes(consultation.name)) {
   presentation.schemas.push(consultation);
   presentation.knownNames.push(consultation.name);
  }
  return presentation;
 }
 schemas(scope) {
  return super.schemas(scope).filter(tool=>!directOnly.has(tool.name));
 }
 sdkSchemas(scope) {
  return super.sdkSchemas(scope).filter(tool=>!directOnly.has(tool.name));
 }
 collapses(name,scope,nested) {
  if(directOnly.has(name))return nested;
  return direct.has(name)?false:super.collapses(name,scope,nested);
 }
}
