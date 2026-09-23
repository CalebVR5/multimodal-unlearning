"""Report the Python, PyTorch, CUDA, and GPU environment."""

import importlib.metadata
import json
import platform
import sys


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


report = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "packages": {
        name: package_version(name)
        for name in ("torch", "transformers", "accelerate", "peft")
    },
    "cuda_available": False,
    "cuda_version": None,
    "gpus": [],
}

try:
    import torch
except ImportError:
    pass
else:
    report["cuda_available"] = torch.cuda.is_available()
    report["cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        report["gpus"] = [
            {
                "name": torch.cuda.get_device_name(index),
                "memory_gib": round(
                    torch.cuda.get_device_properties(index).total_memory / 1024**3, 2
                ),
            }
            for index in range(torch.cuda.device_count())
        ]

print(json.dumps(report, indent=2))

