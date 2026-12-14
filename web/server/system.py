"""Live readings from the PC: CPU, RAM, disk, network and the GPU (via NVML)."""

import os
import time

import psutil

try:
    import pynvml
    pynvml.nvmlInit()
    _gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    GPU_NAME = pynvml.nvmlDeviceGetName(_gpu)
    GPU_NAME = GPU_NAME.decode() if isinstance(GPU_NAME, bytes) else GPU_NAME
except Exception:  # no NVIDIA GPU / driver
    pynvml, _gpu, GPU_NAME = None, None, None

_BOOT = psutil.boot_time()
_last_net = (time.time(), psutil.net_io_counters())
psutil.cpu_percent(percpu=True)  # first call primes the counters


def _nv(fn, *args, default=None):
    try:
        return fn(_gpu, *args)
    except Exception:
        return default


def gpu() -> dict | None:
    if _gpu is None:
        return None
    mem = _nv(pynvml.nvmlDeviceGetMemoryInfo)
    util = _nv(pynvml.nvmlDeviceGetUtilizationRates)
    power = _nv(pynvml.nvmlDeviceGetPowerUsage)
    limit = _nv(pynvml.nvmlDeviceGetEnforcedPowerLimit)
    return {
        "name": GPU_NAME,
        "util": util.gpu if util else None,
        "mem_util": util.memory if util else None,
        "vram_used_gb": round(mem.used / 2**30, 2) if mem else None,
        "vram_total_gb": round(mem.total / 2**30, 2) if mem else None,
        "temp_c": _nv(pynvml.nvmlDeviceGetTemperature, 0),
        "power_w": round(power / 1000, 1) if power else None,
        "power_limit_w": round(limit / 1000) if limit else None,
        "fan": _nv(pynvml.nvmlDeviceGetFanSpeed),
        "clock_mhz": _nv(pynvml.nvmlDeviceGetClockInfo, 1),
        "mem_clock_mhz": _nv(pynvml.nvmlDeviceGetClockInfo, 2),
    }


def vram_used_gb() -> float | None:
    mem = _nv(pynvml.nvmlDeviceGetMemoryInfo) if _gpu is not None else None
    return mem.used / 2**30 if mem else None


def process(pid: int | None) -> dict | None:
    if not pid:
        return None
    try:
        p = psutil.Process(pid)
        with p.oneshot():
            return {"pid": pid, "rss_gb": round(p.memory_info().rss / 2**30, 2),
                    "cpu": round(p.cpu_percent(), 1), "threads": p.num_threads()}
    except psutil.Error:
        return None


def sample(worker_pid: int | None = None) -> dict:
    global _last_net
    now = time.time()
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    disk = psutil.disk_usage("/")
    net = psutil.net_io_counters()
    dt = max(now - _last_net[0], 1e-6)
    rx = (net.bytes_recv - _last_net[1].bytes_recv) / dt
    tx = (net.bytes_sent - _last_net[1].bytes_sent) / dt
    _last_net = (now, net)
    cores = psutil.cpu_percent(percpu=True)
    return {
        "t": round(now, 1),
        "cpu": round(sum(cores) / len(cores), 1),
        "cpu_cores": cores,
        "cpu_count": len(cores),
        "load": [round(x, 2) for x in os.getloadavg()],
        "ram_used_gb": round((vm.total - vm.available) / 2**30, 2),
        "ram_total_gb": round(vm.total / 2**30, 2),
        "ram_cache_gb": round(getattr(vm, "cached", 0) / 2**30, 2),
        "swap_used_gb": round(sw.used / 2**30, 2),
        "disk_used_gb": round(disk.used / 2**30, 1),
        "disk_total_gb": round(disk.total / 2**30, 1),
        "net_rx_mbps": round(rx * 8 / 1e6, 2),
        "net_tx_mbps": round(tx * 8 / 1e6, 2),
        "uptime_s": int(now - _BOOT),
        "gpu": gpu(),
        "worker": process(worker_pid),
    }
