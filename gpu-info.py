import torch
import subprocess

print("=== LINUXCLOUD-AI GPU REPORT ===")

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)

    print("GPU:", gpu.name)
    print("VRAM:", round(gpu.total_memory / 1024**3, 2), "GB")
    print("Compute capability:", f"{gpu.major}.{gpu.minor}")
    print("CUDA version:", torch.version.cuda)

    print("\n=== NVIDIA STATUS ===")
    subprocess.run(["nvidia-smi"])
else:
    print("No CUDA-compatible GPU detected.")
