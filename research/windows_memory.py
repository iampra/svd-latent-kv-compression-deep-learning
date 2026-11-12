"""Win32 working set and private commit, not Python-only tracemalloc."""
import ctypes
from ctypes import wintypes
import os
from functools import lru_cache


class Counters(ctypes.Structure):
    _fields_ = [("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD)]+[
        (name,ctypes.c_size_t) for name in ("PeakWorkingSetSize","WorkingSetSize",
        "QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage","QuotaPeakNonPagedPoolUsage",
        "QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage","PrivateUsage")]


@lru_cache(maxsize=1)
def libraries():
    if os.name!="nt":raise RuntimeError("This measurement implementation is Windows-specific")
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    psapi=ctypes.WinDLL("psapi",use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    return kernel,psapi


def process_memory(pid=None):
    kernel,psapi=libraries()
    handle=kernel.OpenProcess(0x410,False,os.getpid() if pid is None else pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    try:
        info=Counters();info.cb=ctypes.sizeof(info)
        if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(info),info.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"rss":info.WorkingSetSize,"private_commit":info.PrivateUsage,
                "lifetime_peak_rss":info.PeakWorkingSetSize,"lifetime_peak_commit":info.PeakPagefileUsage}
    finally:kernel.CloseHandle(handle)
