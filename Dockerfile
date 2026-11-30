# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d AS uv
FROM docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04@sha256:020bc241a628776338f4d4053fed4c38f6f7f3d7eb5919fecb8de313bb8ba47c
WORKDIR /opt/mendset
COPY --from=uv /uv /usr/local/bin/uv
ARG APT_FETCH_USER=_apt
RUN apt-get -o APT::Sandbox::User=$APT_FETCH_USER update && DEBIAN_FRONTEND=noninteractive apt-get -o APT::Sandbox::User=$APT_FETCH_USER install -y --no-install-recommends \
    build-essential ca-certificates cmake curl git libgomp1 libnuma1 libibverbs1 \
    libssl-dev ninja-build patch pkg-config python3 && rm -rf /var/lib/apt/lists/*
COPY env/ env/
COPY scripts/ scripts/
COPY sglang/ sglang/
ENV UV_PYTHON_INSTALL_DIR=/opt/python RUSTUP_TOOLCHAIN=1.100.0 CARGO_BUILD_JOBS=4
RUN test "$(uname -m)" = x86_64 && uv python install 3.11.15 && uv venv --seed --python 3.11.15 /opt/env && \
    sed '/_aarch64\.whl/d' env/requirements-serving.txt > /tmp/serving.txt && \
    cat env/requirements-serving-x86-wheels.txt >> /tmp/serving.txt && \
    uv pip install --python /opt/env/bin/python --no-cache --no-deps --index-strategy unsafe-best-match -r /tmp/serving.txt && \
    curl -fsSL https://sh.rustup.rs -o /tmp/rustup.sh && \
    sh /tmp/rustup.sh -y --profile minimal --default-toolchain "$RUSTUP_TOOLCHAIN" && \
    mkdir -p /tmp/patches && ln -s "$PWD/sglang/patches/gptoss-mendset.patch" /tmp/patches/ && \
    PATH="/root/.cargo/bin:$PATH" CARGO_TARGET_DIR=/tmp/cargo-build PATCH_DIR=/tmp/patches STAGES="base builds" \
    bash scripts/install.sh /opt/env "$PWD/work" && bash scripts/build_gptoss_rank_memory.sh && \
    rm -rf /tmp/cargo-build /root/.cargo /root/.rustup /root/.cache work/builds/gptoss-mendset work/sglang/.git
COPY configs/ configs/
COPY ghostserve/ ghostserve/
COPY harness/ harness/
COPY docs/gptoss-120b/ docs/gptoss-120b/
COPY deploy/container.py deploy/container.py
ENV PATH="/opt/env/bin:${PATH}" PYTHONPATH=/opt/mendset/work/builds/gptoss-rank-memory/python:/opt/mendset \
    HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=/tmp/mendset-jit XDG_CACHE_HOME=/tmp/mendset-cache \
    MAX_JOBS=4 NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 30000
ENTRYPOINT ["python", "-u", "-m", "deploy.container"]
CMD ["serve"]
