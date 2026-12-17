fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    // Keep LibTorch's CUDA backend registered even with Linux --as-needed.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed,-ltorch");
        if let Ok(root) = std::env::var("LIBTORCH") {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{root}/lib");
        }
    }
}
