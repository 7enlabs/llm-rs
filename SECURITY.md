# Security

## What this project handles

llm-rs loads GGUF weight files, runs inference, and can serve an OpenAI-compatible endpoint.
It does not handle credentials, it makes no network calls of its own, and the endpoint binds
to loopback by default.

## Reporting

Report privately to security@7enlabs.dev, or through GitHub's "Report a vulnerability" on the
repository. Do not open a public issue. Expect an answer within five working days.

## In scope

- A crafted GGUF file that makes the loader read or write outside its buffers.
- A prompt or model that makes the server leak memory it should not, or hang without an error.
- The HTTP endpoint answering a request it should refuse.

## Out of scope

Timing differences between quantized kernels, memory use that follows from the model file the
user chose to load, and anything that requires running the binary with arguments that already
imply arbitrary code execution.
