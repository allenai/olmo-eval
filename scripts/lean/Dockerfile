FROM ubuntu:24.04

# Comparator mounts a tmpfs at /run/user after binding / read-only.
RUN apt-get update && apt-get install -y --no-install-recommends \
    bubblewrap ca-certificates curl git python3 python3-venv zstd \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/user
ENV PATH="/opt/lean-env/toolchain/bin:${PATH}"
ENV MATHLIB_CACHE_PARALLEL_MAX=8
WORKDIR /opt/lean-env
COPY lakefile.toml lake-manifest.json lean-toolchain ./
# Set permissions in the installation layer to avoid copying the entire
# toolchain and Mathlib cache into a second layer.
# Finish cached build metadata while the installed dependencies are writable.
# Lake/Mathlib also invoke Git as the runtime user; trust only these installed repos.
RUN mkdir -p /opt/lean-env/toolchain && \
    curl --fail --location --retry 3 \
    https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst \
    | tar --zstd -xf - --strip-components=1 -C /opt/lean-env/toolchain && \
    LEAN_NUM_THREADS=2 lake exe cache get && \
    LEAN_NUM_THREADS=2 lake build Mathlib && \
    LEAN_NUM_THREADS=2 lake exe cache clean! && \
    chmod -R a+rX /opt/lean-env && \
    for package in /opt/lean-env/.lake/packages/*; do \
        git config --system --add safe.directory "$package"; \
    done
USER 65534:65534
WORKDIR /tmp
