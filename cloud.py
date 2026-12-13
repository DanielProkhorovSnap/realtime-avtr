"""Modal definitions. Use launch.py to stage, test, then deploy."""

import os
from pathlib import Path

import modal

from realtime.catalog import CUSTOM, ROOT

turn = {k: os.getenv(k) for k in ("TURN_URL", "TURN_USERNAME", "TURN_CREDENTIAL")}
azure = {
    k: os.getenv(k)
    for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT")
}

AVTR = "eb1e5a89ed7bec3debe712b090efd676b3a420bd"
# Speech runs in Azure OpenAI, so the GPU only renders AVTR-1.
GPU = "L40S"
HERE = Path(__file__).parent
# Engines in the volume only load on the GPU model that built them.
cache = modal.Volume.from_name(f"realtime-avtr-{GPU.lower()}-v1", create_if_missing=True)
mount = {str(ROOT): cache}
setup = modal.App("realtime-avtr-prepare", include_source=False)
app = modal.App("realtime-avtr", include_source=False)


def source(image):
    return (
        image.add_local_python_source("realtime")
        .add_local_file(HERE / "cloud.py", "/root/cloud.py")
        .add_local_dir(HERE / "portraits", str(CUSTOM))
    )


# CUDA 12.8/PyTorch runtime for AVTR-1, installed from its pinned source revision.
base = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .apt_install(
        "ca-certificates",
        "curl",
        "libopus-dev",
        "libglib2.0-0",
        "libgl1",
        "libgomp1",
        "build-essential",
    )
    .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("tensorrt-cu12==10.11.0.33", extra_index_url="https://pypi.nvidia.com")
    .pip_install(
        "numpy==2.0.2",
        "einops==0.8.1",
        "safetensors==0.5.3",
        "huggingface_hub==0.36.0",
        "onnx==1.18.0",
        "onnx-graphsurgeon==0.5.8",
        "onnxruntime-gpu==1.22.0",
        "imageio>=2.37,<3",
        "imageio-ffmpeg==0.6.0",
        "opencv-contrib-python==4.11.0.86",
        "tqdm>=4.67",
        "attrs>=25",
        "tenacity>=9",
        "kornia==0.8.1",
        "scikit-image==0.25.2",
        "soxr==0.4.0",
        "roma>=1.5.4,<2",
        "httpx==0.28.1",
        "soundfile==0.13.1",
        "aiohttp>=3.11,<4",
        "websockets==15.0.1",
        "aiortc==1.14.0",
        "av==16.1.0",
        "mediapipe==0.10.32",
    )
    .run_commands(
        "mkdir -p /opt/avatar",
        f"curl -fsSL --retry 3 https://codeload.github.com/avaturn-live/avtr-1/tar.gz/{AVTR} "
        "-o /tmp/avatar.tar.gz && tar -xzf /tmp/avatar.tar.gz -C /opt/avatar --strip-components=1",
        "python -m pip install --no-deps /opt/avatar",
        "python -c 'import torch,tensorrt,aiortc,mediapipe,websockets,avtr1_renderer.pipeline'",
    )
    # AVTR-1's prebuilt TensorRT plugins target conda-forge's libstdc++ (GLIBCXX_3.4.32+),
    # newer than Ubuntu 22.04's GCC 12 runtime.
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends software-properties-common "
        "&& add-apt-repository -y ppa:ubuntu-toolchain-r/test "
        "&& apt-get install -y --no-install-recommends libstdc++6 && rm -rf /var/lib/apt/lists/*",
        "grep -q GLIBCXX_3.4.32 /usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    )
    .env(
        {
            "AVTR1_LOCAL_STORAGE": "/models/avtr",
            "HF_HOME": "/tmp/huggingface",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "OMP_NUM_THREADS": "2",
            "OPENCV_IO_MAX_IMAGE_PIXELS": "4194304",
        }
    )
)
inference = source(base.env({"HF_HUB_OFFLINE": "1"}))
web_image = source(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("starlette>=0.49,<2")
    .add_local_dir(
        HERE / "web", "/web", ignore=lambda p: p.suffix not in {".js", ".css", ".html", ".svg"}
    )
)


@setup.function(
    image=source(base),
    timeout=3600,
    volumes=mount,
    memory=8192,
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.getenv("HF_TOKEN")})],
)
def download():
    from realtime.setup_models import download as fetch

    fetch()
    cache.commit()


@setup.function(image=inference, timeout=7200, volumes=mount, gpu=GPU, cpu=6, memory=32768)
def build(force: bool):
    from realtime.setup_models import compile_engines, smoke

    cache.reload()
    compile_engines(force)
    cache.commit()
    smoke()
    cache.commit()


@app.cls(
    image=inference,
    gpu=GPU,
    cpu=6,
    memory=32768,
    volumes=mount,
    max_containers=1,
    timeout=1950,
    startup_timeout=300,
    scaledown_window=300,
    secrets=[modal.Secret.from_dict(azure)]
    + ([modal.Secret.from_dict(turn)] if turn["TURN_URL"] else []),
)
# Prefer a GPU within 2,500 km of Frankfurt, near Azure in Sweden and European callers
# (1.5x). A hard EU region left calls waiting for L40S capacity, so fall back anywhere.
@modal.experimental.localized(target_location="frankfurt", preferred_distance="medium")
class Worker:
    @modal.enter()
    def load(self):
        from realtime.session import Runtime

        self.runtime = Runtime()

    @modal.method()
    def warm(self):
        """No-op. Starting the container runs load(); the idle window keeps it resident."""

    @modal.method()
    async def call(self, queue, ticket, avatar, voice):
        await self.runtime.run(queue, ticket, avatar, voice)


@app.function(
    image=web_image,
    timeout=300,
    volumes=mount,
    max_containers=2,
    secrets=[modal.Secret.from_dict({"AVTR_KEY": os.getenv("AVTR_KEY")})],
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def site():
    from realtime.gateway import website

    return website(os.environ["AVTR_KEY"], Worker())
