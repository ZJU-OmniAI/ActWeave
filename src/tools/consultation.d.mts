import Tools from '@deepseek-ai/dsh-tools';

export type ObservationRequest={id:string;evidence?:{frames:{step:number;camera:string}[];action_range:[number,number]};long_context?:boolean};
export const observationParameters:Record<string,any>;
export const postEvidenceParameters:Record<string,any>;

export default class ConsultationTools extends Tools {
 beginSegment: (args:any,callId:string,parent:string,index:number)=>Promise<void>;
 endSegment: (callId:string,result:any,error:any)=>Promise<any>;
 afterCell?: (request:any,exec:any)=>Promise<any[]>;
}
