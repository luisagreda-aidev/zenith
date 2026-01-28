import torch
import sys
import os
import time

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from zenith_core.layers.omni import OmniNeuron
from zenith_core.layers.kan import ZenithKANLayer

def print_status(msg, status):
    color = "\033[92m" if status == "OK" else "\033[91m"
    print(f"[{color}{status}\033[0m] {msg}")

def test_system():
    print("\n🔬 ZENITH DIAGNOSTIC PROTOCOL")
    print("=============================")
    
    # 1. GPU Check
    if torch.cuda.is_available():
        print_status(f"GPU Detected: {torch.cuda.get_device_name(0)}", "OK")
        device = torch.device("cuda")
        # VRAM Check
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   └── VRAM: {vram:.2f} GB")
    else:
        print_status("No GPU detected. Running in CPU mode (NOT RECOMMENDED)", "FAIL")
        device = torch.device("cpu")

    # 2. Tensor Core Math
    try:
        a = torch.randn(4096, 4096).to(device)
        b = torch.randn(4096, 4096).to(device)
        start = time.time()
        c = torch.matmul(a, b)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        dt = time.time() - start
        print_status(f"Matrix Mult (4k x 4k): {dt*1000:.2f}ms", "OK")
    except Exception as e:
        print_status(f"Math Error: {e}", "FAIL")
        return False

    # 3. Omni-Neuron Integrity
    try:
        omni = OmniNeuron(64).to(device)
        x = torch.randn(16, 64, 28, 28).to(device)
        out = omni(x)
        if out.shape == x.shape:
            print_status("Omni-Neuron V2 (Spatial)", "OK")
        else:
            raise ValueError("Shape mismatch")
    except Exception as e:
        print_status(f"Omni-Neuron Failed: {e}", "FAIL")
        return False

    # 4. KAN Layer Integrity
    try:
        kan = ZenithKANLayer(128, 10).to(device)
        x = torch.randn(32, 128).to(device)
        out = kan(x)
        if out.shape == (32, 10):
            print_status("Kolmogorov-Arnold Network (KAN)", "OK")
        else:
            raise ValueError("Shape mismatch")
    except Exception as e:
        print_status(f"KAN Layer Failed: {e}", "FAIL")
        return False

    print("\n✅ SYSTEM GREEN. READY FOR SINGULARITY.")
    return True

if __name__ == "__main__":
    success = test_system()
    sys.exit(0 if success else 1)
