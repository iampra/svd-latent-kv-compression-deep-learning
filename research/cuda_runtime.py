"""Shared CUDA-only execution contract for the pending experiment suite."""
import torch


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("This pending experiment requires CUDA; CPU fallback is disabled")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    return torch.device("cuda:0")


def hardware():
    device=require_cuda()
    props=torch.cuda.get_device_properties(device)
    return {"device":str(device),"gpu":props.name,"total_vram_bytes":props.total_memory,
            "torch":torch.__version__,"torch_cuda":torch.version.cuda,"tf32":False,
            "matmul_precision":torch.get_float32_matmul_precision()}


def synchronize(device):
    if torch.device(device).type=="cuda":
        torch.cuda.synchronize(device)
