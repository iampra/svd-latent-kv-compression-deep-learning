"""Frozen executable GPU study definitions for the November 9 handoff."""
import argparse
import json
from pathlib import Path

SOURCES={
    "qwen05":("Qwen/Qwen2.5-0.5B","060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "math15":("Qwen/Qwen2.5-Math-1.5B","4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"),
    "distill15":("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B","ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"),
    "qwen15":("Qwen/Qwen2.5-1.5B","8faed761d45a263340a0528343f099c05c9a4323"),
    "qwen3":("Qwen/Qwen2.5-3B","3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"),
    "llama1":("meta-llama/Llama-3.2-1B","4e20de362430cd3b72f300e6b0f18e50e7166e08"),
    "llama3":("meta-llama/Llama-3.2-3B","13afe5124825b4f3751f836b40dafda64c1ed062"),
}
CONFIG_ROOT=Path("configs/research/gpu")
RESULT_ROOT=Path("results/research/gpu")


def posix(path):
    return Path(path).as_posix()


def definitions():
    configs={}
    jobs=[]
    def job(name,group,module,args,output,kind,deps=(),optional=False,config=None):
        jobs.append({"id":name,"group":group,"command":["-m",module]+args,"output":posix(output),
            "kind":kind,"dependencies":list(deps),"optional":optional,"config":posix(config) if config else None})
    for name,(model,revision) in SOURCES.items():
        path=CONFIG_ROOT/("full_"+name+".json")
        output=RESULT_ROOT/("full_"+name)
        configs[path]={"model_id":model,"revision":revision,"device":"cuda","sequence_length":1024,
            "calibration_sequences":128,"evaluation_windows":None,"seeds":[0,1,2],
            "rank_fractions":[i/8 for i in range(1,9)],"budgets":[.75,.5,.25],"chunk_size":1024,
            "threads":6,"initialization_seed":0,"numerical_gate_version":2,"full_protocol":True,
            "max_calibration_hours":48,"half_storage_baseline":True,
            "factor_directory":posix(Path("factors/research/gpu")/("full_"+name)),"output":posix(output)}
        gated=name.startswith("llama")
        group="gated" if gated else "core" if name in {"qwen05","math15","distill15"} else "text_extended"
        deps=[]
        if not gated:
            job("pilot_"+name,"profiles","research.gpu_pilot",["--profile",name],RESULT_ROOT/("pilot_"+name),"pilot")
            deps=["pilot_"+name]
        job("full_"+name,group,"research.run_text",["--config",posix(path)],output,"text",deps,gated,path)
        if name in {"qwen05","math15","distill15"}:
            memory_path=CONFIG_ROOT/("memory_"+name+".json")
            memory_out=RESULT_ROOT/("memory_"+name)
            configs[memory_path]={"source_config":posix(path),"output":posix(memory_out),"contexts":[128,1024,2048],"repeats":3,"decode_tokens":8}
            job("memory_"+name,"systems","research.gpu_memory",["--config",posix(memory_path)],memory_out,"memory",["full_"+name],config=memory_path)
        if name in {"math15","distill15"}:
            reasoning_path=CONFIG_ROOT/("reasoning_"+name+".json")
            reasoning_out=RESULT_ROOT/("reasoning_"+name)
            configs[reasoning_path]={"source_config":posix(path),"output":posix(reasoning_out),"indices":list(range(4,104)),
                "sampling_seeds":[17,29,43],"max_new_tokens":2048,"temperature":.6,"top_p":.95,
                "allocation_conditions":["energy_b50","loss_b50_seed0","loss_b50_seed1","loss_b50_seed2"]}
            job("reasoning_"+name,"reasoning","research.gpu_reasoning",["--config",posix(reasoning_path)],reasoning_out,"reasoning",["full_"+name],config=reasoning_path)
            activation_path=CONFIG_ROOT/("activation_"+name+".json")
            activation_out=RESULT_ROOT/("activation_"+name)
            configs[activation_path]={"source_config":posix(path),"output":posix(activation_out),"ridge_fraction":1e-4,
                "factor_directory":posix(Path("factors/research/gpu")/("activation_"+name))}
            job("activation_"+name,"activation","research.gpu_activation",["--config",posix(activation_path)],activation_out,"activation",["full_"+name],config=activation_path)
    opt_path=CONFIG_ROOT/"opt27.json"
    configs[opt_path]={"tag":"opt27-gpu-handoff","dtype":"float16","budgets":[.75,.5,.25],"seeds":[0,1,2],
        "seq_len":1024,"n_calibration":128,"calib_chunk":1024,"eval_chunk":256,"max_windows":None,
        "max_task_examples":None,"smoke":False,"model_id":"facebook/opt-2.7b","revision":"905a4b602cda5c501f1b3a2650a4152680238254",
        "results_dir":posix(RESULT_ROOT/"opt27"),"factors_dir":"factors/research/gpu/opt27"}
    job("opt27","text_extended","research.gpu_opt",["--config",posix(opt_path)],RESULT_ROOT/"opt27","opt",config=opt_path)
    manifest=RESULT_ROOT/"audio_multispeaker_manifest.json"
    job("audio_manifest","multimodal","research.gpu_audio_manifest",[
        "--repo","openslr/librispeech_asr","--revision","71cacbfb7e2354c4226d01e70d77d5fca3d04ba1",
        "--file","clean/validation/0000.parquet","--output",posix(manifest)],manifest,"audio_manifest")
    job("audio_multispeaker","multimodal","research.run_audio",["--device","cuda","--data-config",posix(manifest),
        "--output",posix(RESULT_ROOT/"audio_multispeaker")],RESULT_ROOT/"audio_multispeaker","audio",["audio_manifest"])
    job("video_length_control","multimodal","research.run_video",["--device","cuda","--length-matched-text",
        "--output",posix(RESULT_ROOT/"video_length_control")],RESULT_ROOT/"video_length_control","video")
    suite={"version":1,"planned_at":"2026-11-09","jobs":jobs,"agent_tasks":[
        {"id":"external_palu_or_quantized_baseline","status":"implementation_required","reason":"A matched published external method has not been reproduced; activation comparator is an in-house variant"},
        {"id":"native_deepseek_mla","status":"adapter_required","reason":"Qwen distill is not native MLA; select a pinned checkpoint, profile capacity and implement its joint latent cache separately"},
        {"id":"labeled_video_qa","status":"dataset_and_scorer_required","reason":"Fixture teacher KL and repeated-text length control are not human-labeled video-QA accuracy"},
        {"id":"independent_reproduction","status":"independent_person_required","reason":"Automated checks and this agent's report are not independent replication"},
        {"id":"human_source_and_submission_review","status":"human_required","reason":"Accountable authors must verify sources, interpretation and submission claims"}]}
    configs[CONFIG_ROOT/"suite.json"]=suite
    return configs


def write():
    for path,value in definitions().items():
        if path.exists() and json.loads(path.read_text())!=value:
            raise ValueError(f"Refusing to overwrite a different frozen configuration: {path}")
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true",required=True)
    parser.parse_args()
    write()
