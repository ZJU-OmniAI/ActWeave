import {readFile} from 'node:fs/promises';
import path from 'node:path';

export async function systemPrompt(root:string) {
 return (await readFile(path.join(root,'src/agent/prompt.txt'),'utf8')).trimEnd();
}
