fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:vexport-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}
