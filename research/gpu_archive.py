"""Export source/results/factors and verify every member before cloud deletion."""
import argparse
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import subprocess
import tarfile


def digest_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def safe_name(name):
    p=PurePosixPath(name)
    return not p.is_absolute() and not (p.parts and ":" in p.parts[0]) and ".." not in p.parts and not any(part==".env" or part.startswith(".env.") for part in p.parts)


def verify(path):
    with tarfile.open(path,"r:gz") as archive:
        members=archive.getmembers()
        if any(not safe_name(m.name) or not m.isfile() for m in members):
            raise ValueError("Unsafe archive member")
        names=[m.name for m in members]
        if len(names)!=len(set(names)):
            raise ValueError("Duplicate archive member")
        manifest=json.load(archive.extractfile("EXPORT_MANIFEST.json"))
        expected=manifest["files"]
        if set(names)!=set(expected)|{"EXPORT_MANIFEST.json"}:
            raise ValueError("Archive member list differs from export manifest")
        for name,wanted in expected.items():
            digest=hashlib.sha256()
            with archive.extractfile(name) as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b""):digest.update(block)
            if digest.hexdigest()!=wanted:
                raise ValueError("Archive member hash mismatch: "+name)
    print(f"Verified {len(expected)} source/result/factor files",flush=True)
    return manifest


def create(destination):
    target=Path(destination).resolve()
    if not str(target).endswith(".tar.gz"):
        raise ValueError("Export path must end in .tar.gz")
    if target.exists():
        raise FileExistsError("Refusing to overwrite an existing export")
    if Path("results/research/gpu/session/queue.lock").exists():
        raise RuntimeError("GPU queue is active; archive only after it exits")
    tracked=subprocess.check_output(["git","ls-files","-z"]).decode().split("\0")
    allowed={"adapters","allocation","compression","configs","data","evaluation","opt","protocol","research","runner","schemas","scripts","tests","results"}
    selected=set()
    for name in tracked:
        if not name:continue
        path=Path(name)
        if (path.parts[0] in allowed or path.name.startswith("requirements") or path.name in {"README.md","GPU_AGENT_HANDOFF.md",".gitignore",".gitattributes"}) and safe_name(path.as_posix()):
            selected.add(path)
    for root in (Path("results/research/gpu"),Path("results/research/project-report"),Path("factors/research/gpu")):
        if root.exists():
            selected.update(p for p in root.rglob("*") if p.is_file() and p.suffix!=".lock")
    files={}
    for path in sorted(selected):
        if path.is_symlink() or not safe_name(path.as_posix()):
            raise ValueError("Refusing symlink or unsafe export path: "+str(path))
        if path.resolve()==target:continue
        if path.is_file():files[path.as_posix()]=digest_file(path)
    manifest={"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"files":files,
        "scope":"tracked project source/evidence plus new GPU outputs/factors; credentials and downloaded model/data caches excluded"}
    target.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(target,"w:gz") as archive:
        for name,expected in files.items():
            archive.add(name,arcname=name,recursive=False)
            if digest_file(name)!=expected:
                raise RuntimeError("A source changed during export; retain this failed export and retry: "+name)
        content=(json.dumps(manifest,indent=2)+"\n").encode()
        info=tarfile.TarInfo("EXPORT_MANIFEST.json")
        info.size=len(content)
        archive.addfile(info,io.BytesIO(content))
    verify(target)
    target.with_name(target.name+".sha256").write_text(digest_file(target)+"  "+target.name+"\n",encoding="utf-8",newline="\n")
    print(str(target),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output")
    mode.add_argument("--verify")
    args=parser.parse_args()
    verify(args.verify) if args.verify else create(args.output)
