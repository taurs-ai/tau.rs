//! Compiled prefill profiles and pure, device/geometry-aware default selection.
//! Native launch/FFI stays in the parent; policy tests need no CUDA device.

/// Immutable geometry and strategy of a compiled prefill kernel. The registry
/// creates these descriptors; parsing accepts only registered combinations.
/// Model preparation resolves a descriptor before allocating/capturing work.
/// The native ID carries the same geometry into dispatch and device receipts;
/// it contains no tensor values, GPU resources or per-request state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8PrefillProfile {
    tile_m: usize,
    tile_n: usize,
    warps: usize,
    stages: usize,
    group_m: usize,
    strategy: PrefillStrategy,
}

/// Identifies the native body used with a tile. Only automatic selection can
/// construct specialized profiles; an exact public pipeline retains its own ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefillStrategy {
    Pipeline,
    GateUp(u8),
    MaskedTail,
}

/// Build-time calibration for short FP8 projections. Model construction
/// supplies hardware identity; row binding checks these measured N/K pairs
/// before using the shared 32×64 pipeline with masked input and output rows.
struct MaskedTailPreset {
    capability: (i32, i32),
    multiprocessors: usize,
    shapes: &'static [(usize, usize)],
}

const MASKED_TAIL_PRESETS: &[MaskedTailPreset] = &[MaskedTailPreset {
    capability: (12, 0),
    multiprocessors: 36,
    shapes: &[
        (18432, 2560),
        (12288, 2560),
        (8192, 2560),
        (1024, 2560),
        (2560, 9216),
        (2560, 4096),
    ],
}];

/// Immutable resource limits read once by model construction. Pure profile
/// selection uses this snapshot when binding row counts; graph replay retains
/// the result and never queries device properties or performs calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8PrefillHardware {
    pub capability: (i32, i32),
    pub multiprocessors: usize,
    pub shared_bytes_per_block: usize,
}

/// A build-time gate/up preset binds one measured GPU and projection shape to
/// a native kernel. Eager and prepared callers use the same automatic lookup;
/// explicit pipeline requests always retain their original implementation.
struct GateUpPreset {
    capability: (i32, i32),
    multiprocessors: usize,
    shape: (usize, usize, usize),
    profile: Fp8PrefillProfile,
}

/// Identifies the prepared producer that submits one output projection. Callers
/// supply this while recording prefill so equal matrix shapes in unrelated
/// layers cannot select a preset for the wrong role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8TmaOutputRole {
    MlpDown,
    GdnOutput,
    AttentionOutput,
}

/// Role group generated from a single native TMA registry row. GDN and
/// attention share the same output schedule and exact matrix geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TmaPresetRole {
    Input,
    GdnAttentionOutput,
    MlpDown,
}

/// Immutable choice for a prepared, complete-tile projection with tensor maps.
/// Only the build-time registry creates these choices. The model binds the
/// encoded activation workspace and weight views while building its program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8TmaProfile {
    pub(super) slot: u8,
    capability: (i32, i32),
    multiprocessors: usize,
    shape: (usize, usize, usize),
    shared_bytes: usize,
    role: TmaPresetRole,
}

impl Fp8TmaProfile {
    /// Dynamic shared memory required by the selected tensor-map kernel.
    pub const fn shared_bytes(self) -> usize {
        self.shared_bytes
    }
}

impl Fp8PrefillProfile {
    const MASKED_TAIL: Self = Self {
        strategy: PrefillStrategy::MaskedTail,
        ..Self::compiled(32, 64, 4, 2, 1)
    };

    const fn compiled(
        tile_m: usize,
        tile_n: usize,
        warps: usize,
        stages: usize,
        group_m: usize,
    ) -> Self {
        Self {
            tile_m,
            tile_n,
            warps,
            stages,
            group_m,
            strategy: PrefillStrategy::Pipeline,
        }
    }

    /// Stable low-sixteen-bit ABI code, disjoint from the BF16 store receipt.
    pub const fn id(self) -> i32 {
        match self.strategy {
            PrefillStrategy::MaskedTail => return 14,
            PrefillStrategy::GateUp(slot) => return 0x8000 | slot as i32,
            PrefillStrategy::Pipeline => {}
        }
        0x4000
            | (self.tile_m / 32).trailing_zeros() as i32
            | ((((self.tile_n / 64) - 1) as i32) << 2)
            | (((self.warps / 2).trailing_zeros() as i32) << 3)
            | (((self.stages - 2) as i32) << 5)
            | ((self.group_m.trailing_zeros() as i32) << 7)
    }

    /// Operand staging bytes; callers compare this with cold device limits.
    pub const fn shared_bytes(self) -> usize {
        (self.tile_m + self.tile_n) * 128 * self.stages
    }
}

/// FP8 prefill selection policy shared by serving, preparation and tests.
/// Exact tiled requests retain the original kernel for fewer than 16 token rows.
/// These choices change operand reuse only; quantization and scale order stay
/// unchanged. Auto uses measured local geometry presets and retains 32x64 on
/// unmeasured devices/shapes. Baseline remains an explicit control.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Fp8PrefillKernel {
    Baseline = 0,
    Tiled32x64 = 1,
    Tiled32x128 = 2,
    Vector32x64 = 3,
    Vector32x128 = 4,
    Pipeline32x64 = 5,
    Pipeline32x128 = 6,
    Vector64x64 = 7,
    Vector64x128 = 8,
    Pipeline64x64 = 9,
    Pipeline64x128 = 10,
    Vector128x64 = 11,
    Pipeline128x64 = 12,
    Vector128x128 = 13,
    #[default]
    Auto = 255,
    Configured(Fp8PrefillProfile),
}

impl Fp8PrefillKernel {
    /// Selects the calibrated input projection for stable prepared operands.
    /// Eager execution and explicit developer controls resolve via `select`.
    pub fn prepared_tma(
        self,
        hardware: Fp8PrefillHardware,
        rows: usize,
        columns: usize,
        inner: usize,
    ) -> Option<Fp8TmaProfile> {
        self.prepared_tma_preset(hardware, (rows, columns, inner), TmaPresetRole::Input)
    }

    /// Selects a TMA output preset only for the recorded role and complete tile.
    /// Explicit profiles and unsupported geometry keep the ordinary projection.
    pub fn prepared_output_tma(
        self,
        hardware: Fp8PrefillHardware,
        rows: usize,
        columns: usize,
        inner: usize,
        role: Fp8TmaOutputRole,
    ) -> Option<Fp8TmaProfile> {
        let role = match role {
            Fp8TmaOutputRole::MlpDown => TmaPresetRole::MlpDown,
            Fp8TmaOutputRole::GdnOutput | Fp8TmaOutputRole::AttentionOutput => {
                TmaPresetRole::GdnAttentionOutput
            }
        };
        self.prepared_tma_preset(hardware, (rows, columns, inner), role)
    }

    /// Shares the cold hardware and capacity checks for every role in the table.
    fn prepared_tma_preset(
        self,
        hardware: Fp8PrefillHardware,
        shape: (usize, usize, usize),
        role: TmaPresetRole,
    ) -> Option<Fp8TmaProfile> {
        if self != Self::Auto {
            return None;
        }
        TMA_PRESETS.iter().copied().find(|preset| {
            preset.capability == hardware.capability
                && preset.multiprocessors == hardware.multiprocessors
                && preset.shape == shape
                && preset.role == role
        })
    }

    /// Resolve a request against actual cold hardware limits. Resource-invalid
    /// exact requests fail; automatic policy retains its qualified fallback.
    pub fn resolve_hardware(
        self,
        hardware: Fp8PrefillHardware,
        n: usize,
        k: usize,
        rows: usize,
    ) -> Result<Self, String> {
        let selected = self.select(hardware, n, k, rows);
        if let Self::Configured(profile) = selected
            && profile.shared_bytes() > hardware.shared_bytes_per_block
        {
            return Err(format!(
                "FP8 prefill {selected} needs {} shared bytes; device limit is {}",
                profile.shared_bytes(),
                hardware.shared_bytes_per_block
            ));
        }
        Ok(selected)
    }

    /// Pure lookup for a hardware snapshot already validated by construction.
    /// The 36-SM preset is measured with three operand banks and captured BF16
    /// output. Other hardware retains its previous policy. More SMs never
    /// imply a higher warp count per CTA; resource limits also qualify a preset.
    pub fn select(
        self,
        hardware: Fp8PrefillHardware,
        n: usize,
        k: usize,
        rows: usize,
    ) -> Self {
        if self == Self::Auto && rows < 16 {
            let profile = Fp8PrefillProfile::MASKED_TAIL;
            if rows >= 2
                && profile.shared_bytes() <= hardware.shared_bytes_per_block
                && MASKED_TAIL_PRESETS.iter().any(|preset| {
                    preset.capability == hardware.capability
                        && preset.multiprocessors == hardware.multiprocessors
                        && preset.shapes.contains(&(n, k))
                })
            {
                return Self::Configured(profile);
            }
            return Self::Baseline;
        }
        if self == Self::Auto
            && let Some(preset) = GATE_UP_PRESETS.iter().find(|preset| {
                preset.capability == hardware.capability
                    && preset.multiprocessors == hardware.multiprocessors
                    && preset.shape == (rows, n, k)
                    && preset.profile.shared_bytes() <= hardware.shared_bytes_per_block
            })
        {
            return Self::Configured(preset.profile);
        }
        if self == Self::Auto
            && hardware.capability == (12, 0)
            && hardware.multiprocessors == 36
            && hardware.shared_bytes_per_block >= 32 * 1024
        {
            let group = match (n, k, rows) {
                (18432 | 12288 | 8192, 2560, 128..=256)
                | (12288 | 8192, 2048, 128..=256)
                | (2560, 9216 | 4096, 193..=256)
                | (1024, 2560 | 2048, 193..=256) => Some(4),
                (2048, 4096, 128..=192) => Some(2),
                _ => None,
            };
            if let Some(group) = group {
                return Self::Configured(Fp8PrefillProfile::compiled(
                    64, 64, 4, 2, group,
                ));
            }
        }
        self.resolve(hardware.capability, n, k, rows)
    }
    /// Native selector used by FFI and receipts. Unresolved Auto remains invalid
    /// at the launch boundary; construction/preparation must resolve it first.
    pub const fn id(self) -> i32 {
        match self {
            Self::Baseline => 0,
            Self::Tiled32x64 => 1,
            Self::Tiled32x128 => 2,
            Self::Vector32x64 => 3,
            Self::Vector32x128 => 4,
            Self::Pipeline32x64 => 5,
            Self::Pipeline32x128 => 6,
            Self::Vector64x64 => 7,
            Self::Vector64x128 => 8,
            Self::Pipeline64x64 => 9,
            Self::Pipeline64x128 => 10,
            Self::Vector128x64 => 11,
            Self::Pipeline128x64 => 12,
            Self::Vector128x128 => 13,
            Self::Auto => 255,
            Self::Configured(profile) => profile.id(),
        }
    }

    /// Selects a measured local profile by geometry and row-size band. Model
    /// construction retains GPU capability; this pure lookup runs when an eager
    /// step or prepared program binds rows, never querying the device in replay.
    /// Explicit profiles stay exact, and untuned devices/shapes retain 32x64.
    pub fn resolve(
        self,
        capability: (i32, i32),
        n: usize,
        k: usize,
        rows: usize,
    ) -> Self {
        if self != Self::Auto || rows < 16 {
            return self.effective(rows);
        }
        if capability != (12, 0) {
            return Self::Tiled32x64;
        }
        let profiles = match (n, k) {
            (18432, 2560) => [
                Self::Pipeline32x64,
                Self::Pipeline64x64,
                Self::Pipeline64x64,
                Self::Pipeline128x64,
            ],
            (2560, 9216) => [
                Self::Pipeline32x128,
                Self::Pipeline32x64,
                Self::Pipeline64x128,
                Self::Pipeline64x64,
            ],
            (12288, 2560) => [
                Self::Pipeline32x64,
                Self::Pipeline64x64,
                Self::Pipeline64x128,
                Self::Pipeline64x128,
            ],
            (2560, 4096) => [
                Self::Pipeline32x128,
                Self::Pipeline32x64,
                Self::Vector32x128,
                Self::Pipeline64x64,
            ],
            (8192, 2560) => [
                Self::Pipeline32x64,
                Self::Pipeline64x128,
                Self::Vector32x128,
                Self::Pipeline64x128,
            ],
            (1024, 2560) => [
                Self::Baseline,
                Self::Pipeline32x64,
                Self::Pipeline32x64,
                Self::Pipeline32x128,
            ],
            (12288, 2048) => [
                Self::Pipeline32x64,
                Self::Pipeline64x64,
                Self::Pipeline64x128,
                Self::Pipeline64x128,
            ],
            (2048, 4096) => [
                Self::Pipeline32x64,
                Self::Pipeline64x64,
                Self::Pipeline64x64,
                Self::Pipeline64x128,
            ],
            (1024, 2048) => [
                Self::Baseline,
                Self::Pipeline32x64,
                Self::Pipeline32x64,
                Self::Pipeline64x64,
            ],
            (2048, 512) => [
                Self::Pipeline32x64,
                Self::Pipeline64x64,
                Self::Pipeline64x64,
                Self::Pipeline64x64,
            ],
            (8192, 2048) => [
                Self::Pipeline32x64,
                Self::Pipeline64x128,
                Self::Vector32x128,
                Self::Pipeline64x128,
            ],
            (512, 2048) => [
                Self::Baseline,
                Self::Baseline,
                Self::Pipeline64x64,
                Self::Pipeline64x64,
            ],
            _ => return Self::Tiled32x64,
        };
        let band = if rows <= 32 {
            0
        } else if rows <= 64 {
            1
        } else if rows <= 192 {
            2
        } else {
            3
        };
        profiles[band]
    }

    /// Vector/shared staging requires aligned 16-byte global operands. The
    /// model bridge checks this before recording an explicit profile.
    pub fn uses_vector_loads(self) -> bool {
        matches!(self, Self::Configured(_)) || (3..=13).contains(&self.id())
    }

    /// Exact compiled choices for correctness gates and offline tuning. Serving
    /// uses its retained selection; this list does not run an automatic sweep.
    pub fn exact_profiles() -> &'static [Self] {
        EXACT_PROFILES
    }

    /// Row counts used by model construction to prepare native resources before
    /// graph capture. Include each calibration entry even for nonstandard chunks.
    pub fn preparation_rows() -> impl Iterator<Item = usize> {
        [16, 32, 64, 140, 256, 512, 1024]
            .into_iter()
            .chain(GATE_UP_PRESETS.iter().map(|preset| preset.shape.0))
    }

    /// Validate a device receipt against public profiles and internal automatic
    /// strategies. Model-level qualification uses this after the projection
    /// bridge checks the exact selected ID for each launch.
    pub fn is_compiled_id(id: i32) -> bool {
        id == Fp8PrefillProfile::MASKED_TAIL.id()
            || EXACT_PROFILES.iter().any(|p| p.id() == id)
            || GATE_UP_PRESETS.iter().any(|p| p.profile.id() == id)
    }

    /// Bind a resolved strategy to the real row count at enqueue. Only the
    /// internal masked pipeline handles 2–15 rows. One-row execution remains
    /// with the model's decode selector; exact profiles retain their fallback.
    pub fn effective(self, rows: usize) -> Self {
        if self == Self::Configured(Fp8PrefillProfile::MASKED_TAIL) {
            return if (2..16).contains(&rows) {
                self
            } else {
                Self::Baseline
            };
        }
        if rows < 16 { Self::Baseline } else { self }
    }
}

include!(concat!(env!("OUT_DIR"), "/fp8_prefill_profiles.rs"));

const fn all_exact_profiles() -> [Fp8PrefillKernel; 14 + CONFIGURED_PROFILES.len()] {
    use Fp8PrefillKernel::*;
    let legacy = [
        Baseline,
        Tiled32x64,
        Tiled32x128,
        Vector32x64,
        Vector32x128,
        Pipeline32x64,
        Pipeline32x128,
        Vector64x64,
        Vector64x128,
        Pipeline64x64,
        Pipeline64x128,
        Vector128x64,
        Pipeline128x64,
        Vector128x128,
    ];
    let mut result = [Baseline; 14 + CONFIGURED_PROFILES.len()];
    let mut i = 0;
    while i < 14 {
        result[i] = legacy[i];
        i += 1;
    }
    let mut j = 0;
    while j < CONFIGURED_PROFILES.len() {
        result[i + j] = CONFIGURED_PROFILES[j];
        j += 1;
    }
    result
}
const EXACT_PROFILES: &[Fp8PrefillKernel] = &all_exact_profiles();

impl std::fmt::Display for Fp8PrefillKernel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Self::Configured(p) = self {
            match p.strategy {
                PrefillStrategy::GateUp(slot) => {
                    return write!(formatter, "dense-gate-up[{slot}]");
                }
                PrefillStrategy::MaskedTail => {
                    return formatter.write_str("masked-tail:32,64");
                }
                PrefillStrategy::Pipeline => {}
            }
            return if p.group_m == 1 {
                write!(
                    formatter,
                    "pipeline:{},{},{},{}",
                    p.tile_m, p.tile_n, p.warps, p.stages
                )
            } else {
                write!(
                    formatter,
                    "pipeline:{},{},{},{},{}",
                    p.tile_m, p.tile_n, p.warps, p.stages, p.group_m
                )
            };
        }
        formatter.write_str(match self {
            Self::Configured(_) => unreachable!(),
            Self::Auto => "auto",
            Self::Baseline => "baseline",
            Self::Tiled32x64 => "tiled:32,64",
            Self::Tiled32x128 => "tiled:32,128",
            Self::Vector32x64 => "vector:32,64",
            Self::Vector32x128 => "vector:32,128",
            Self::Pipeline32x64 => "pipeline:32,64",
            Self::Pipeline32x128 => "pipeline:32,128",
            Self::Vector64x64 => "vector:64,64",
            Self::Vector64x128 => "vector:64,128",
            Self::Pipeline64x64 => "pipeline:64,64",
            Self::Pipeline64x128 => "pipeline:64,128",
            Self::Vector128x64 => "vector:128,64",
            Self::Pipeline128x64 => "pipeline:128,64",
            Self::Vector128x128 => "vector:128,128",
        })
    }
}

impl std::str::FromStr for Fp8PrefillKernel {
    type Err = String;

    /// Accepts only compiled staging/pipeline profiles; arbitrary tiles
    /// cannot bypass resource validation or silently become another profile.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if let Some(fields) = value.strip_prefix("pipeline:") {
            let parsed = fields
                .split(',')
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>();
            if let Ok(mut values) = parsed {
                if values.len() == 4 {
                    values.push(1);
                }
                if values.len() == 5 {
                    return CONFIGURED_PROFILES
                        .iter()
                        .copied()
                        .find(|kernel| {
                            let Self::Configured(p) = kernel else {
                                return false;
                            };
                            values == [p.tile_m, p.tile_n, p.warps, p.stages, p.group_m]
                        })
                        .ok_or_else(|| {
                            format!("uncompiled FP8 prefill profile {value:?}")
                        });
                }
            }
        }
        match value {
            "auto" => Ok(Self::Auto),
            "baseline" => Ok(Self::Baseline),
            "tiled:32,64" => Ok(Self::Tiled32x64),
            "tiled:32,128" => Ok(Self::Tiled32x128),
            "vector:32,64" => Ok(Self::Vector32x64),
            "vector:32,128" => Ok(Self::Vector32x128),
            "pipeline:32,64" => Ok(Self::Pipeline32x64),
            "pipeline:32,128" => Ok(Self::Pipeline32x128),
            "vector:64,64" => Ok(Self::Vector64x64),
            "vector:64,128" => Ok(Self::Vector64x128),
            "pipeline:64,64" => Ok(Self::Pipeline64x64),
            "pipeline:64,128" => Ok(Self::Pipeline64x128),
            "vector:128,64" => Ok(Self::Vector128x64),
            "pipeline:128,64" => Ok(Self::Pipeline128x64),
            "vector:128,128" => Ok(Self::Vector128x128),
            _ => Err(format!(
                "invalid FP8 prefill kernel {value:?}; use auto, baseline, \
                or an exact compiled tiled/vector/pipeline:M,N profile \
                or pipeline:M,N,W,S[,G]"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_tensor_maps_require_a_matching_automatic_preset() {
        for preset in TMA_PRESETS
            .iter()
            .filter(|preset| preset.role == TmaPresetRole::Input)
        {
            let (m, n, k) = preset.shape;
            let hardware = Fp8PrefillHardware {
                capability: preset.capability,
                multiprocessors: preset.multiprocessors,
                shared_bytes_per_block: preset.shared_bytes,
            };
            assert_eq!(
                Fp8PrefillKernel::Auto.prepared_tma(hardware, m, n, k),
                Some(*preset)
            );
            assert_eq!(
                Fp8PrefillKernel::Pipeline64x128.prepared_tma(hardware, m, n, k),
                None
            );
            assert_eq!(Fp8PrefillKernel::Auto.prepared_tma(hardware, 1, n, k), None);
            assert_eq!(
                Fp8PrefillKernel::Auto.prepared_tma(hardware, m, n - 1, k),
                None
            );
            for other in [
                Fp8PrefillHardware {
                    capability: (8, 9),
                    ..hardware
                },
                Fp8PrefillHardware {
                    multiprocessors: 0,
                    ..hardware
                },
            ] {
                assert_eq!(Fp8PrefillKernel::Auto.prepared_tma(other, m, n, k), None);
            }
        }
    }

    #[test]
    fn output_tensor_maps_require_the_callers_role_and_full_chunk() {
        use Fp8TmaOutputRole::{AttentionOutput, GdnOutput, MlpDown};

        for preset in TMA_PRESETS
            .iter()
            .filter(|preset| preset.role != TmaPresetRole::Input)
        {
            let (rows, columns, inner) = preset.shape;
            let hardware = Fp8PrefillHardware {
                capability: preset.capability,
                multiprocessors: preset.multiprocessors,
                shared_bytes_per_block: preset.shared_bytes,
            };
            // Recording a generic projection with equal dimensions cannot
            // opt into the output ring through the input preset lookup.
            assert_ne!(
                Fp8PrefillKernel::Auto.prepared_tma(hardware, rows, columns, inner),
                Some(*preset)
            );
            for role in [AttentionOutput, GdnOutput, MlpDown] {
                let expected = match (preset.role, role) {
                    (
                        TmaPresetRole::GdnAttentionOutput,
                        AttentionOutput | GdnOutput,
                    )
                    | (TmaPresetRole::MlpDown, MlpDown) => Some(*preset),
                    _ => None,
                };
                let select = |cfg, m, n, k| {
                    Fp8PrefillKernel::Auto.prepared_output_tma(cfg, m, n, k, role)
                };
                assert_eq!(select(hardware, rows, columns, inner), expected);
                for request in
                    [Fp8PrefillKernel::Baseline, Fp8PrefillKernel::Pipeline64x128]
                {
                    assert_eq!(
                        request
                            .prepared_output_tma(hardware, rows, columns, inner, role),
                        None
                    );
                }
                assert_eq!(select(hardware, 1, columns, inner), None);
                assert_eq!(select(hardware, rows - 1, columns, inner), None);
                assert_eq!(select(hardware, rows, columns - 1, inner), None);
                assert_eq!(select(hardware, rows, columns, inner - 1), None);
                for unknown in [
                    Fp8PrefillHardware {
                        capability: (8, 9),
                        ..hardware
                    },
                    Fp8PrefillHardware {
                        multiprocessors: 0,
                        ..hardware
                    },
                ] {
                    assert_eq!(select(unknown, rows, columns, inner), None);
                }
            }
        }
    }

    #[test]
    fn measured_warp_presets_require_hardware_resources_geometry_and_rows() {
        let hardware = Fp8PrefillHardware {
            capability: (12, 0),
            multiprocessors: 36,
            shared_bytes_per_block: 99 * 1024,
        };
        let expected = "pipeline:64,64,4,2,4".parse::<Fp8PrefillKernel>().unwrap();
        for rows in [128, 140, 192, 255] {
            assert_eq!(
                Fp8PrefillKernel::Auto.select(hardware, 18432, 2560, rows),
                expected
            );
        }
        let gate_up = Fp8PrefillKernel::Auto.select(hardware, 18432, 2560, 256);
        assert_eq!(gate_up.id(), 0x8000);
        assert!(gate_up.uses_vector_loads());
        assert!(gate_up.to_string().parse::<Fp8PrefillKernel>().is_err());
        assert!(!Fp8PrefillKernel::exact_profiles().contains(&gate_up));
        assert_eq!(
            Fp8PrefillKernel::Auto.select(
                Fp8PrefillHardware {
                    shared_bytes_per_block: 48 * 1024 - 1,
                    ..hardware
                },
                18432,
                2560,
                256,
            ),
            expected
        );
        assert_eq!(
            Fp8PrefillKernel::Auto.select(hardware, 12288, 2560, 256),
            expected
        );
        for rows in [1, 16, 32, 64, 127, 257, 512, 1024] {
            assert_eq!(
                Fp8PrefillKernel::Auto.select(hardware, 18432, 2560, rows),
                Fp8PrefillKernel::Auto.resolve((12, 0), 18432, 2560, rows)
            );
        }
        for unmeasured in [
            Fp8PrefillHardware {
                multiprocessors: 84,
                ..hardware
            },
            Fp8PrefillHardware {
                capability: (10, 3),
                ..hardware
            },
            Fp8PrefillHardware {
                shared_bytes_per_block: 32 * 1024 - 1,
                ..hardware
            },
        ] {
            assert_eq!(
                Fp8PrefillKernel::Auto.select(unmeasured, 18432, 2560, 256),
                Fp8PrefillKernel::Auto.resolve(unmeasured.capability, 18432, 2560, 256)
            );
        }
        assert_eq!(
            Fp8PrefillKernel::Baseline.select(hardware, 18432, 2560, 256),
            Fp8PrefillKernel::Baseline
        );
        assert_eq!(
            Fp8PrefillKernel::Auto.select(hardware, 1234, 2560, 256),
            Fp8PrefillKernel::Tiled32x64
        );
        assert_eq!(
            Fp8PrefillKernel::Auto.select(hardware, 2560, 9216, 140),
            Fp8PrefillKernel::Pipeline64x128
        );
    }

    #[test]
    fn configured_ids_and_requests_match_the_compiled_registry() {
        let mut ids = std::collections::BTreeSet::new();
        for &kernel in Fp8PrefillKernel::exact_profiles() {
            assert!(ids.insert(kernel.id()), "duplicate native profile ID");
            assert_eq!(kernel.id() & (1 << 16), 0);
            assert_eq!(
                kernel.to_string().parse::<Fp8PrefillKernel>().unwrap(),
                kernel
            );
            if let Fp8PrefillKernel::Configured(profile) = kernel {
                assert!(profile.shared_bytes() <= 96 * 1024);
                assert!(profile.warps.is_power_of_two());
                let valid = Fp8PrefillHardware {
                    capability: (12, 0),
                    multiprocessors: 36,
                    shared_bytes_per_block: 99 * 1024,
                };
                assert_eq!(
                    kernel.resolve_hardware(valid, 18432, 2560, 256).unwrap(),
                    kernel
                );
                let limited = Fp8PrefillHardware {
                    shared_bytes_per_block: profile.shared_bytes() - 1,
                    ..valid
                };
                assert!(kernel.resolve_hardware(limited, 18432, 2560, 256).is_err());
            }
        }
        for request in [
            "pipeline:128,128,4,2",
            "pipeline:64,256,4,2",
            "pipeline:64,128,3,2",
            "pipeline:64,128,4,9",
            "pipeline:64,128,4,2,3",
        ] {
            assert!(request.parse::<Fp8PrefillKernel>().is_err(), "{request}");
        }
    }

    /// Automatic selection must preserve explicit requests, reject unqualified
    /// hardware/geometry promotion and bind the intended measured row-size band.
    #[test]
    fn automatic_prefill_policy_is_device_geometry_and_row_qualified() {
        use Fp8PrefillKernel::*;
        assert_eq!(Auto.resolve((12, 0), 18432, 2560, 256), Pipeline128x64);
        assert_eq!(Auto.resolve((12, 0), 18432, 2560, 140), Pipeline64x64);
        assert_eq!(Auto.resolve((12, 0), 18432, 2560, 32), Pipeline32x64);
        assert_eq!(Auto.resolve((12, 0), 12288, 2048, 256), Pipeline64x128);
        assert_eq!(Auto.resolve((12, 0), 512, 2048, 64), Baseline);
        for gpu in [(9, 0), (10, 0), (10, 3), (12, 1)] {
            assert_eq!(Auto.resolve(gpu, 18432, 2560, 256), Tiled32x64);
        }
        assert_eq!(Auto.resolve((12, 0), 1234, 2560, 256), Tiled32x64);
        for rows in [1, 12, 15] {
            assert_eq!(Auto.resolve((12, 0), 18432, 2560, rows), Baseline);
        }
        for &profile in Fp8PrefillKernel::exact_profiles() {
            assert_eq!(profile.resolve((12, 0), 18432, 2560, 256), profile);
        }
        assert_eq!("auto".parse::<Fp8PrefillKernel>().unwrap(), Auto);
    }
    #[test]
    fn masked_tail_selection_is_private_and_scoped_to_real_rows() {
        use Fp8PrefillKernel::{Auto, Baseline};
        let local = Fp8PrefillHardware {
            capability: (12, 0),
            multiprocessors: 36,
            shared_bytes_per_block: 24 * 1024,
        };
        let shapes = [
            (18432, 2560),
            (12288, 2560),
            (8192, 2560),
            (1024, 2560),
            (2560, 9216),
            (2560, 4096),
        ];
        for (n, k) in shapes {
            for rows in 2..16 {
                let kernel = Auto.resolve_hardware(local, n, k, rows).unwrap();
                assert_eq!(kernel.id(), 14, "rows={rows} n={n} k={k}");
                assert_eq!(kernel.effective(rows), kernel);
                for outside in [0, 1, 16, 17, 256] {
                    assert_eq!(kernel.effective(outside), Baseline);
                }
                assert!(
                    kernel.uses_vector_loads() && Fp8PrefillKernel::is_compiled_id(14)
                );
                assert!(!Fp8PrefillKernel::exact_profiles().contains(&kernel));
                assert!(kernel.to_string().parse::<Fp8PrefillKernel>().is_err());
                for profile in Fp8PrefillKernel::exact_profiles() {
                    assert_eq!(profile.select(local, n, k, rows), Baseline);
                }
            }
            for rows in [0, 1, 16, 17, 255, 256, 257] {
                assert_ne!(Auto.select(local, n, k, rows).id(), 14);
            }
        }
        for hardware in [
            Fp8PrefillHardware {
                shared_bytes_per_block: 24 * 1024 - 1,
                ..local
            },
            Fp8PrefillHardware {
                multiprocessors: 48,
                ..local
            },
            Fp8PrefillHardware {
                capability: (9, 0),
                ..local
            },
            Fp8PrefillHardware {
                capability: (10, 3),
                ..local
            },
        ] {
            assert_eq!(Auto.select(hardware, 18432, 2560, 12), Baseline);
        }
        for (n, k) in [(18432, 2048), (2560, 2560), (8192, 2048)] {
            assert_eq!(Auto.select(local, n, k, 12), Baseline);
        }
    }

    #[test]
    fn validates_compiled_profiles_and_preserves_small_row_policy() {
        assert_eq!(Fp8PrefillKernel::default(), Fp8PrefillKernel::Auto);
        for &profile in Fp8PrefillKernel::exact_profiles() {
            assert_eq!(
                profile.to_string().parse::<Fp8PrefillKernel>().unwrap(),
                profile
            );
            assert_eq!(profile.effective(1), Fp8PrefillKernel::Baseline);
            assert_eq!(profile.effective(15), Fp8PrefillKernel::Baseline);
            assert_eq!(profile.effective(16), profile);
        }
        assert!("tiled:64,128".parse::<Fp8PrefillKernel>().is_err());
    }
}
