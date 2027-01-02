//! Build script for rustcv-camera.
//! Compiles platform-specific C/ObjC/C++ bridge code selected via `CARGO_CFG_TARGET_OS`
//! and `CARGO_FEATURE_*` environment variables (supporting cross-compilation cleanly).

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_LIBCAMERA");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        build_avf_bridge();
    } else if target_os == "linux" && std::env::var_os("CARGO_FEATURE_LIBCAMERA").is_some() {
        build_libcamera_bridge();
    }
}

fn build_avf_bridge() {
    println!("cargo:rerun-if-changed=src/backend/macos/bridge.h");
    println!("cargo:rerun-if-changed=src/backend/macos/bridge_internal.h");
    println!("cargo:rerun-if-changed=src/backend/macos/bridge.m");
    println!("cargo:rerun-if-changed=src/backend/macos/bridge_pixel.m");
    println!("cargo:rerun-if-changed=src/backend/macos/bridge_discovery.m");
    println!("cargo:rerun-if-changed=src/backend/macos/bridge_controls.m");

    cc::Build::new()
        .files([
            "src/backend/macos/bridge.m",
            "src/backend/macos/bridge_pixel.m",
            "src/backend/macos/bridge_discovery.m",
            "src/backend/macos/bridge_controls.m",
        ])
        // Enable Automatic Reference Counting — simplifies ObjC memory management.
        .flag("-fobjc-arc")
        // Enable Clang modules for AVFoundation/CoreMedia/CoreVideo headers.
        .flag("-fmodules")
        .compile("avf_bridge");

    // Link system frameworks required by AVFoundation camera capture.
    println!("cargo:rustc-link-lib=framework=AVFoundation");
    println!("cargo:rustc-link-lib=framework=CoreMedia");
    println!("cargo:rustc-link-lib=framework=CoreVideo");
    println!("cargo:rustc-link-lib=framework=Foundation");
    // Accelerate.framework provides vImageScale_ARGB8888 for SIMD-accelerated
    // resolution scaling when the hardware delivers at a different resolution
    // than the user requested.
    println!("cargo:rustc-link-lib=framework=Accelerate");
}

fn build_libcamera_bridge() {
    println!("cargo:rerun-if-changed=src/backend/libcamera/bridge.h");
    println!("cargo:rerun-if-changed=src/backend/libcamera/bridge.cpp");
    println!("cargo:rerun-if-env-changed=LIBCAMERA_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=LIBCAMERA_LIB_DIR");

    let mut include_dirs: Vec<String> = Vec::new();
    let mut lib_dirs: Vec<String> = Vec::new();
    let mut libs: Vec<String> = Vec::new();

    if let Ok(inc) = std::env::var("LIBCAMERA_INCLUDE_DIR") {
        if !inc.trim().is_empty() {
            include_dirs.push(inc);
        }
    }
    if let Ok(lib) = std::env::var("LIBCAMERA_LIB_DIR") {
        if !lib.trim().is_empty() {
            lib_dirs.push(lib);
        }
    }

    if include_dirs.is_empty() {
        let cflags = std::process::Command::new("pkg-config")
            .args(["--cflags", "libcamera"])
            .output();
        let ldflags = std::process::Command::new("pkg-config")
            .args(["--libs", "libcamera"])
            .output();

        match (cflags, ldflags) {
            (Ok(c), Ok(l)) if c.status.success() && l.status.success() => {
                for tok in String::from_utf8_lossy(&c.stdout).split_whitespace() {
                    if let Some(dir) = tok.strip_prefix("-I") {
                        include_dirs.push(dir.to_string());
                    }
                }
                for tok in String::from_utf8_lossy(&l.stdout).split_whitespace() {
                    if let Some(dir) = tok.strip_prefix("-L") {
                        lib_dirs.push(dir.to_string());
                    } else if let Some(name) = tok.strip_prefix("-l") {
                        libs.push(name.to_string());
                    }
                }
            }
            _ => {
                panic!(
                    "rustcv-camera feature `libcamera` requires system libcamera headers and libraries.\n\
                     Install `libcamera-dev` and `pkg-config` (e.g., `sudo apt install libcamera-dev pkg-config` \
                     on Debian/Ubuntu/Raspberry Pi OS), or set `LIBCAMERA_INCLUDE_DIR` and `LIBCAMERA_LIB_DIR`."
                );
            }
        }
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("src/backend/libcamera/bridge.cpp")
        .flag_if_supported("-std=c++17")
        .warnings(true);
    for dir in &include_dirs {
        build.include(dir);
    }
    build.compile("rustcv_libcamera_bridge");

    for dir in &lib_dirs {
        println!("cargo:rustc-link-search=native={dir}");
    }
    if libs.is_empty() {
        println!("cargo:rustc-link-lib=camera");
        println!("cargo:rustc-link-lib=camera-base");
    } else {
        for lib in &libs {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
