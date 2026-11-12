"""Validate and record reuse of an unchanged native reference under a new rank grid."""
import json
from pathlib import Path
import shutil

from research.common import file_hash, write_json


OLD=Path("configs/research/qwen05_full_cpu.json")
NEW=Path("configs/research/qwen05_quartergrid_cpu.json")


def validate_reference_reuse(old,new):
    if set(old)!=set(new):
        raise ValueError("Reference reuse requires the same configuration fields")
    changed={key for key in old if old[key]!=new[key]}
    if not changed <= {"rank_fractions","output"}:
        raise ValueError("Reference inputs changed: "+str(sorted(changed)))
    if old["output"]==new["output"]:
        raise ValueError("A rank-grid revision needs a separate output directory")


def run():
    old=json.loads(OLD.read_text())
    new=json.loads(NEW.read_text())
    validate_reference_reuse(old,new)
    old_root=Path(old["output"])
    if json.loads((old_root/"manifest.json").read_text())["config"]!=old:
        raise ValueError("Original reference manifest differs from source configuration")
    source=old_root/"metrics/uncompressed.json"
    target=Path(new["output"])/"metrics/uncompressed.json"
    if target.exists() and file_hash(target)!=file_hash(source):
        raise ValueError("Existing target reference differs; refusing to overwrite")
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        shutil.copyfile(source,target)
    write_json(target.parent.parent/"native_reference_reuse.json",{
        "source":str(source),"source_sha256":file_hash(source),
        "target":str(target),"target_sha256":file_hash(target),
        "old_config_sha256":file_hash(OLD),"new_config_sha256":file_hash(NEW),
        "reason":"Only rank grid/output changed; native weights, inputs, precision and scoring are identical",
        "new_native_measurement":False})
    print("Validated identical native reference reuse",flush=True)


if __name__=="__main__":run()
