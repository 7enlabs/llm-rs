# Two stages, because the Rust toolchain is 1.4 GB and none of it belongs in the runtime image.
FROM rust:1-slim-bookworm AS build
WORKDIR /src
COPY . .
# Both binaries in one call: copying a file the build stage never produced fails at the
# COPY below, not here, and the error names the wrong stage. The first version of this file
# did exactly that with llm-tensors.
RUN cargo build --release -p llm-bench --bin llm-gen --bin llm-tensors \
 && strip target/release/llm-gen target/release/llm-tensors

# nvidia/cuda runtime base, as #413 asks for. The binary in this image is the default CPU
# build: building the CUDA backend needs no vendor libraries (it dlopens them), so a CUDA
# binary is produced by adding "--features cuda" to the cargo line above and nothing else
# changes. The driver and libcudart are mounted at run time by the container runtime.
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04
COPY --from=build /src/target/release/llm-gen /usr/local/bin/llm-gen
COPY --from=build /src/target/release/llm-tensors /usr/local/bin/llm-tensors
ENTRYPOINT ["/usr/local/bin/llm-gen"]
