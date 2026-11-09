"""Freeze a multi-speaker sample from an explicitly pinned speech parquet."""
import argparse
from collections import defaultdict
import io
import random

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import soundfile as sf

from research.common import file_hash,write_json


def run(args):
    if len(args.revision)!=40 or any(c not in "0123456789abcdef" for c in args.revision):
        raise ValueError("Supply an immutable 40-character dataset commit")
    path=hf_hub_download(args.repo,args.file,repo_type="dataset",revision=args.revision)
    table=pq.read_table(path).to_pylist()
    speakers=defaultdict(list)
    excluded=0
    for i,row in enumerate(table):
        info=sf.info(io.BytesIO(row["audio"]["bytes"]))
        if info.samplerate!=16000 or info.channels!=1 or not 0<info.frames<=480000 or not row["text"].strip():
            excluded+=1
            continue
        speakers[str(row.get("speaker_id",str(row["id"]).split("-")[0]))].append(i)
    eligible=sorted(s for s,idx in speakers.items() if len(idx)>=args.per_speaker)
    random.Random(20261109).shuffle(eligible)
    if len(eligible)<args.calibration_speakers*3+args.evaluation_speakers:
        raise ValueError("Pinned shard lacks enough disjoint speakers; choose a documented larger input")
    groups={str(seed):eligible[seed*args.calibration_speakers:(seed+1)*args.calibration_speakers] for seed in range(3)}
    evaluation=eligible[3*args.calibration_speakers:3*args.calibration_speakers+args.evaluation_speakers]
    write_json(args.output,{"dataset":args.repo,"data_revision":args.revision,"dataset_file":args.file,
        "dataset_sha256":file_hash(path),"calibration_indices":{s:[i for sp in group for i in speakers[sp][:args.per_speaker]] for s,group in groups.items()},
        "evaluation_indices":[i for sp in evaluation for i in speakers[sp][:args.per_speaker]],
        "require_disjoint_speakers":True,"generation_max_tokens":128,
        "require_no_audio_truncation":True,"input_filter":"mono 16kHz, 0<duration<=30s, nonempty transcript",
        "excluded_by_input_filter":excluded,
        "speaker_groups":{"calibration":groups,"evaluation":evaluation},
        "selection_seed":20261109,"scope":"fixed speaker-disjoint subset, not official full benchmark"})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repo",required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--file",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--calibration-speakers",type=int,default=4)
    p.add_argument("--evaluation-speakers",type=int,default=12)
    p.add_argument("--per-speaker",type=int,default=8)
    run(p.parse_args())
