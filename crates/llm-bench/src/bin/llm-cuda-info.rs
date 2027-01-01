//! Print the CUDA device facts that make a benchmark comparable: compute capability,
//! SM count, clock and runtime/driver versions. A build without the `cuda` feature
//! exits with a clear message instead of pretending there is a device.

#[cfg(all(feature = "cuda", unix))]
fn main() {
    match llm_core::cuda::device_info() {
        Some(info) => println!("{info}"),
        None => {
            eprintln!("llm-cuda-info: no usable CUDA device");
            std::process::exit(1);
        }
    }
}

#[cfg(not(all(feature = "cuda", unix)))]
fn main() {
    eprintln!("llm-cuda-info: build with --features cuda on Unix");
    std::process::exit(2);
}
