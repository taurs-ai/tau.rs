use std::path::PathBuf;
use std::{collections::BTreeSet, env};

/// Compiles and links tau.rs's native kernels for every build.
fn main() -> cudaforge::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    // Watching the directory makes Cargo rerun this script when a new kernel
    // source is added, before cudaforge can emit per-file dependency tracking.
    println!("cargo:rerun-if-changed=src/kernels");
    println!("cargo:rerun-if-env-changed=TAU_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");

    let output_dir = PathBuf::from(
        env::var_os("OUT_DIR").expect("Cargo must provide OUT_DIR to build scripts"),
    );
    // One registry controls the native instantiations and Rust's accepted exact
    // requests. Generate only metadata; numerical CUDA code stays in its owner.
    let profiles = std::fs::read_to_string("src/kernels/fp8_prefill_profiles.def")
        .expect("read FP8 prefill profile registry");
    let mut generated =
        String::from("const CONFIGURED_PROFILES: &[Fp8PrefillKernel] = &[\n");
    for line in profiles
        .lines()
        .filter(|line| line.starts_with("FP8_PREFILL("))
    {
        let arguments = line
            .trim_start_matches("FP8_PREFILL(")
            .trim_end_matches(')');
        let values = arguments
            .split(',')
            .map(|s| s.trim().parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(values.len(), 5);
        assert!((values[0] + values[1]) * 128 * values[3] <= 96 * 1024);
        generated.push_str(&format!(
            "Fp8PrefillKernel::Configured(Fp8PrefillProfile::compiled({arguments})),\n"
        ));
    }
    generated.push_str("];");
    // Both dispatch layers consume this same table. Reject ambiguous selections
    // and invalid MMA/pipeline geometry before compiling calibration builds.
    let presets = std::fs::read_to_string("src/kernels/fp8_gate_up_presets.def")
        .expect("read FP8 gate/up preset registry");
    let mut slots = BTreeSet::new();
    let mut shapes = BTreeSet::new();
    generated.push_str("\nconst GATE_UP_PRESETS: &[GateUpPreset] = &[\n");
    for row in presets
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("//"))
    {
        let values = row
            .strip_prefix("FP8_GATE_UP(")
            .and_then(|v| v.strip_suffix(')'))
            .expect("expected FP8_GATE_UP(...)")
            .split(',')
            .map(|v| {
                v.trim()
                    .parse::<usize>()
                    .expect("invalid gate/up preset field")
            })
            .collect::<Vec<_>>();
        let [
            slot,
            major,
            minor,
            sms,
            rows,
            columns,
            inner,
            m,
            n,
            w,
            s,
            g,
            matrix_loads,
            reuse_barrier,
            pair_stores,
        ] = values[..]
        else {
            panic!("invalid gate/up preset: {row}")
        };
        assert!(
            slot <= 255 && slots.insert(slot),
            "invalid or duplicate slot: {row}"
        );
        assert!(
            shapes.insert((major, minor, sms, rows, columns, inner)),
            "ambiguous gate/up preset: {row}"
        );
        assert!((major, minor) >= (8, 9) && sms > 0 && rows >= 16 && columns > 0);
        assert!(inner > 0 && inner.is_multiple_of(128));
        assert!(matches!(m, 32 | 64 | 128) && matches!(n, 64 | 128));
        assert!(matches!(w, 2 | 4 | 8 | 16) && (2..=4).contains(&s));
        assert!(matches!(g, 1 | 2 | 4));
        assert!(matrix_loads <= 1 && reuse_barrier <= 1 && pair_stores <= 1);
        generated.push_str(&format!(
            "GateUpPreset {{ capability: ({major}, {minor}), multiprocessors: {sms}, \
             shape: ({rows}, {columns}, {inner}), profile: Fp8PrefillProfile {{ \
             strategy: PrefillStrategy::GateUp({slot}), ..Fp8PrefillProfile::compiled(\
             {m}, {n}, {w}, {s}, {g}) }} }},\n"
        ));
    }
    generated.push_str("];");
    generate_tma_profiles(&mut generated);
    std::fs::write(output_dir.join("fp8_prefill_profiles.rs"), generated)
        .expect("write FP8 prefill profile metadata");
    let toolkit = cudaforge::CudaToolkit::detect()?;
    let mut builder = cudaforge::KernelBuilder::new()
        .source_dir("src/kernels")
        // Include headers and profile registries in the CUDA object cache key.
        .watch([
            "src/kernels",
            "src/kernels/fp8_gate_up_presets.def",
            "src/kernels/fp8_prefill_profiles.def",
            "src/kernels/fp8_prefill_tma.def",
        ])
        .arg("-std=c++17")
        .arg("-O3");
    match env::var("TAU_CUDA_ARCH") {
        Ok(architecture) => {
            cudaforge::GpuArch::parse(&architecture)?;
            builder = builder.compute_cap_arch(&architecture);
        }
        Err(env::VarError::NotPresent) => {
            if let Err(error @ env::VarError::NotUnicode(_)) =
                env::var("CUDA_COMPUTE_CAP")
            {
                return Err(cudaforge::Error::InvalidConfig(format!(
                    "invalid CUDA_COMPUTE_CAP: {error}"
                )));
            }
            let architecture = cudaforge::detect_compute_cap()?.to_nvcc_arch();
            builder = builder.compute_cap_arch(&architecture);
        }
        Err(error) => {
            return Err(cudaforge::Error::InvalidConfig(format!(
                "invalid TAU_CUDA_ARCH: {error}"
            )));
        }
    }
    builder.build_lib(output_dir.join("libtau_cuda_kernels.a"))?;

    println!("cargo:rustc-link-search=native={}", output_dir.display());
    // The standalone crate test harness does not depend on Candle/cudarc, so it
    // needs its own search path for the CUDA runtime and cuBLAS shared libraries.
    println!(
        "cargo:rustc-link-search=native={}",
        toolkit.lib_dir.display()
    );
    println!("cargo:rustc-link-lib=static=tau_cuda_kernels");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cudart");
    if !env::var("TARGET").is_ok_and(|target| target.contains("msvc")) {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    Ok(())
}

/// Generate only the Rust policy for the native TMA templates in the same table.
fn generate_tma_profiles(generated: &mut String) {
    use std::fmt::Write;

    let presets = std::fs::read_to_string("src/kernels/fp8_prefill_tma.def")
        .expect("read FP8 prefill TMA preset registry");
    let mut slots = BTreeSet::new();
    let mut shapes = BTreeSet::new();
    generated.push_str("\nconst TMA_PRESETS: &[Fp8TmaProfile] = &[\n");
    for row in presets
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("//"))
    {
        let fields = row
            .strip_prefix("FP8_TMA(")
            .and_then(|row| row.strip_suffix(')'))
            .expect("expected FP8_TMA(...)");
        let (geometry, role) = fields.rsplit_once(',').expect("missing FP8 TMA role");
        let role = role.trim();
        assert!(matches!(role, "Input" | "GdnAttentionOutput" | "MlpDown"));
        let values = geometry
            .split(',')
            .map(|v| v.trim().parse::<usize>().expect("invalid FP8 TMA field"))
            .collect::<Vec<_>>();
        let [slot, major, minor, sms, rows, cols, k, m, n, stages] = values[..] else {
            panic!("invalid FP8 TMA preset: {row}");
        };
        assert!(
            slot <= 255 && slots.insert(slot),
            "invalid or duplicate slot: {row}"
        );
        assert!(
            shapes.insert((major, minor, sms, rows, cols, k, role)),
            "ambiguous FP8 TMA selection: {row}",
        );
        assert!(major >= 9 && sms > 0 && matches!(m, 64 | 128));
        assert!(matches!(n, 64 | 128) && (2..=4).contains(&stages));
        assert!(
            rows > 1 && rows.is_multiple_of(m) && cols > 0 && cols.is_multiple_of(n)
        );
        assert!(k > 0 && k.is_multiple_of(128));
        assert!(rows.saturating_mul(cols) <= i32::MAX as usize);
        assert!(cols.saturating_mul(k) <= i32::MAX as usize);
        // The native ring aligns each swizzled shared tile to 1024 bytes.
        let shared_bytes = (m + n) * 128 * stages + 1024;
        writeln!(
            generated,
            "Fp8TmaProfile {{ slot: {slot}, capability: ({major}, {minor}), \
             multiprocessors: {sms}, shape: ({rows}, {cols}, {k}), shared_bytes: {shared_bytes}, \
             role: TmaPresetRole::{role} }},"
        )
        .unwrap();
    }
    generated.push_str("];");
}
