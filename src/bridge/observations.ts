import {appendFile,mkdir} from 'node:fs/promises';
import {closeSync,existsSync,openSync,readFileSync,readSync,statSync} from 'node:fs';
import path from 'node:path';

type StoredObservation={observation:any;images:Record<string,{offset:number;length:number}>};

export class ObservationStore {
 private records:Map<number,StoredObservation>|null=null;
 private offset=0;
 private initialized=false;
 private dataPath:string;
 private indexPath:string;
 constructor(private directory:string) {
  this.dataPath=path.join(directory,'observations.bin');
  this.indexPath=path.join(directory,'observations.jsonl');
 }
 private load() {
  if(this.records)return;
  this.records=new Map();
  if(existsSync(this.indexPath)){
   for(const line of readFileSync(this.indexPath,'utf8').split('\n').filter(Boolean)){
    const record:StoredObservation=JSON.parse(line);
    this.records.set(record.observation.step,record);
   }
  }
  if(existsSync(this.dataPath))this.offset=statSync(this.dataPath).size;
 }
 async append(observation:any) {
  this.load();
  if(this.records!.has(observation.step))return this.read(observation.step);
  if(!this.initialized){await mkdir(this.directory,{recursive:true});this.initialized=true;}
  const images:StoredObservation['images']={},buffers:Buffer[]=[];
  let end=this.offset;
  for(const [name,image] of Object.entries(observation.images)){
   const data=Buffer.from(image as string,'base64');
   images[name]={offset:end,length:data.length};buffers.push(data);end+=data.length;
  }
  const record={observation:{...observation,images:Object.keys(images)},images};
  await appendFile(this.dataPath,Buffer.concat(buffers));
  await appendFile(this.indexPath,JSON.stringify(record)+'\n');
  this.offset=end;this.records!.set(observation.step,record);
  return observation;
 }
 read(step:number) {
  this.load();
  const record=this.records!.get(step);
  if(!record)throw new Error('Observation unavailable: '+step);
  const file=openSync(this.dataPath,'r'),images:Record<string,string>={};
  try {
   for(const [name,entry] of Object.entries(record.images)){
    const data=Buffer.allocUnsafe(entry.length);let read=0;
    while(read<data.length){
     const count=readSync(file,data,read,data.length-read,entry.offset+read);
     if(!count)throw new Error('Incomplete observation image: '+step+'/'+name);
     read+=count;
    }
    images[name]=data.toString('base64');
   }
  } finally {closeSync(file);}
  return {...record.observation,images};
 }
 stateAt(step:number) {
  this.load();
  const record=this.records!.get(step);
  if(!record)throw new Error('Observation unavailable: '+step);
  return record.observation.state;
 }
}
