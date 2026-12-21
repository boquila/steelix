fn main() {
    println!("cargo::rustc-check-cfg=cfg(msvc_heap)");
    if cfg!(feature = "heap") && std::env::var("TARGET").as_deref() == Ok("x86_64-pc-windows-msvc")
    {
        println!("cargo::rustc-cfg=msvc_heap");
        println!("cargo::rustc-link-arg-bins=/INFERASANLIBS");
        println!("cargo::rerun-if-env-changed=STEELIX_ASAN_LIB");
        if let Ok(path) = std::env::var("STEELIX_ASAN_LIB") {
            println!("cargo::rustc-link-search=native={path}");
        }
    }
}
