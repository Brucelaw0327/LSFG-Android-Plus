use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// On the host, compile the C++ dxbc translator + C ABI shim so that
// `cargo test -p lsfg-shader` can run the real translation path and golden
// comparison tests. On Android, CMake builds and links these sources into
// lsfg-android; nothing is needed here.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../LSFG-Android-Application/app/src/main/cpp/dxbc_c_abi.cpp");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "android" {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.join("../..");
    let dxbc_root = repo_root.join("lsfg-vk-android/thirdparty/dxbc");
    let shim = repo_root.join("LSFG-Android-Application/app/src/main/cpp/dxbc_c_abi.cpp");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_dir = out_dir.join("dxbc_obj");
    let _ = fs::create_dir_all(&obj_dir);

    for sub in ["src/dxbc", "src/spirv", "src/util"] {
        println!("cargo:rerun-if-changed={}", dxbc_root.join(sub).display());
    }
    println!("cargo:rerun-if-changed={}", dxbc_root.join("include").display());

    let includes = [
        dxbc_root.join("include/dxbc"),
        dxbc_root.join("include/spirv"),
        dxbc_root.join("include/util"),
        dxbc_root.join("include/dxvk"),
    ];

    let mut sources: Vec<PathBuf> = Vec::new();
    for sub in ["src/dxbc", "src/spirv", "src/util"] {
        let dir = dxbc_root.join(sub);
        if let Ok(entries) = fs::read_dir(&dir) {
            let mut files: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().map(|e| e == "cpp").unwrap_or(false))
                .collect();
            files.sort();
            sources.extend(files);
        }
    }
    sources.push(shim);

    let archive = out_dir.join("liblsfg_dxbc_host.a");
    let mut objects: Vec<PathBuf> = Vec::new();
    for (i, src) in sources.iter().enumerate() {
        let obj = obj_dir.join(format!("o{i}.o"));
        let status = Command::new("g++")
            .arg("-std=c++17")
            .arg("-O2")
            .arg("-fPIC")
            .arg("-w")
            .args(includes.iter().map(|p| format!("-I{}", p.display())))
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("failed to invoke g++");
        if !status.success() {
            panic!("failed to compile {}", src.display());
        }
        objects.push(obj);
    }
    let _ = fs::remove_file(&archive);
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&archive)
        .args(&objects)
        .status()
        .expect("failed to invoke ar");
    if !status.success() {
        panic!("failed to create {}", archive.display());
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=lsfg_dxbc_host");
    println!("cargo:rustc-link-lib=stdc++");
    let _ = Path::new("");
}
