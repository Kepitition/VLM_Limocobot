# vla_lab runtime image for the Jetson AGX Thor (JetPack 7 / L4T R39.2, driver CUDA 13.2).
#
# Base: NGC PyTorch 26.05 (arm64 SBSA build; CUDA 13.2.1, PyTorch 2.12.0a0, Python 3.12.3).
# It is the newest NGC PyTorch tag whose CUDA (13.2) is not newer than the Thor's driver
# (26.06+ ship CUDA 13.3-13.5). Its torch build includes sm_110 (Thor).
# Pulled digest (2026-11-19): sha256:222d8b18e671be5c3ef91cb41727a2572a0b23f59ded6c39f373a96946f6f2ba
#
# Build (Thor): cd ~/vla_lab && docker build -t vla_lab:hf-5.23.0 docker/
FROM nvcr.io/nvidia/pytorch:26.05-py3

# transformers 5.23.0: newest release (2026-11-13). Both model cards ask for the latest
# transformers; Qwen3.8-27B's config was written with 5.8.0.dev0, so >= 5.8 is required.
# The NGC torch/torchvision must stay: the build fails if pip changes torch.
RUN python -c "import torch; print(torch.__version__)" > /tmp/torch_before \
 && pip install --no-cache-dir \
      "transformers==5.23.0" \
      "accelerate==1.16.0" \
      "pillow==12.2.0" \
 && python -c "import torch; print(torch.__version__)" | cmp - /tmp/torch_before \
 && python -c "import transformers, accelerate, PIL, torchvision; print('transformers', transformers.__version__, 'accelerate', accelerate.__version__, 'pillow', PIL.__version__, 'torchvision', torchvision.__version__)" \
 && rm /tmp/torch_before

# pytest (same version as the Thor host) for the tests that need torch, e.g.
#   bash docker/run.sh python -m pytest tests/test_engine_hf.py -q
RUN pip install --no-cache-dir "pytest==7.4.4" \
 && python -c "import torch; print(torch.__version__)" | grep -q "nv26.05"

LABEL org.opencontainers.image.title="vla_lab" \
      vla_lab.base="nvcr.io/nvidia/pytorch:26.05-py3" \
      vla_lab.transformers="5.23.0"

WORKDIR /workspace
