import argparse
import json
import sys
import time
import os
import io
import base64
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--gpu", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--runtime-config", type=Path, required=True)
parser.add_argument("--backend", choices=["sam3"], required=True)
args = parser.parse_args()


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from python.runtime.resources import reserve_gpu_memory
runtime = json.loads(args.runtime_config.read_text())
torch.set_num_threads(runtime['cpu']['service_threads'])
root = Path(__file__).resolve().parents[2]


os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
device = torch.device("cuda:0")
torch.cuda.set_device(device)
reservation = reserve_gpu_memory(device, runtime['perception'], root / runtime['resource_domain']['directory'], args.gpu, time.time() + runtime['runtime']['gpu_admission_seconds'])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pyrualean.hosts.sam3_local import LocalSam3
del reservation
torch.cuda.empty_cache()
segmenter = LocalSam3(args.model)
app = FastAPI()
inference_lock = threading.Lock()


class Query(BaseModel):
    image: str
    text: str | None = None
    point: list[int] | None = None
    min_score: float | None = None


@app.get("/health")
async def health():
    return {"backend": args.backend}


@app.post("/segment")
def segment(query: Query):
    image = Image.open(io.BytesIO(base64.b64decode(query.image))).convert("RGB")
    w, h = image.size
    if (query.text is None) == (query.point is None):
        raise HTTPException(422, 'Specify exactly one of text or point')
    if query.point is not None and (len(query.point) != 2 or not (0 <= query.point[0] < h and 0 <= query.point[1] < w)):
        raise HTTPException(422, 'point requires an in-image [row,col] pair')
    if query.text is not None and not query.text.strip():
        raise HTTPException(422, 'text must be nonempty')
    if query.min_score is not None and not 0 <= query.min_score <= 1:
        raise HTTPException(422, 'min_score must be between 0 and 1')
    with inference_lock:
        result = segmenter.segment(np.asarray(image), text_prompt=query.text, point=query.point,
                                   min_score=query.min_score if query.min_score is not None else .2)
    regions = []
    if result.found:
        rows, cols = np.nonzero(result.mask)
        out = io.BytesIO()
        Image.fromarray(result.mask.astype(np.uint8) * 255).save(out, format='PNG')
        regions.append({'mask': base64.b64encode(out.getvalue()).decode(), 'score': result.score,
                        'area': int(result.mask.sum()), 'centroid': [float(rows.mean()), float(cols.mean())],
                        'bbox': result.box if result.box is not None else [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())]})
    return {'found': result.found, 'reason': result.reason, 'backend': args.backend,
            'regions': regions, 'width': w, 'height': h}


uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
