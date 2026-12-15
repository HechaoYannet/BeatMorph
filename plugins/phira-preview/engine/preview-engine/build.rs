// Export the two hybrid-graphics opt-in dwords so the Windows GPU drivers
// assign this OpenGL process to the discrete GPU.  `#[no_mangle] pub static`
// alone does not add a PE export in Rust binaries, hence the linker flags.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rustc-link-arg=/EXPORT:NvOptimusEnablement,DATA");
        println!("cargo:rustc-link-arg=/EXPORT:AmdPowerXpressRequestHighPerformance,DATA");
    }
}
