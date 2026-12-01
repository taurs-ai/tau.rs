//! Immutable, independently configurable FP8 decode-attention tile requests.

use tau_cuda_kernels::DecodeAttentionProfile;

/// Startup QK/PV tile overrides for native FP8 models. Each optional value is an
/// explicit tile; None preserves automatic selection independently on that axis.
/// QK counts context tokens per block, while PV counts output features per block.
///
/// new/parse validate requests before model allocation. Engine/loader conversion
/// retains this value and GatedAttention passes it to cold program preparation.
/// resolve merges explicit requests with measured starting tiles, allowing new
/// GPUs to be tuned. An all-auto request requires a measured profile. Fused
/// execution is selected explicitly. Replay uses the prepared geometry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Fp8DecodeAttentionConfig {
    qk_tile: Option<usize>,
    pv_tile: Option<usize>,
    fused: bool,
}

impl Fp8DecodeAttentionConfig {
    /// Validates explicit kernel geometry. The eight-partial PV implementation
    /// uses eight threads per feature, limiting a block to 128 features/1024 threads.
    pub fn new(qk_tile: Option<usize>, pv_tile: Option<usize>) -> Result<Self, String> {
        for (name, value, maximum) in [("QK", qk_tile, 8192), ("PV", pv_tile, 128)] {
            if value.is_some_and(|n| n < 32 || n > maximum || !n.is_power_of_two()) {
                return Err(format!(
                    "FP8 decode attention {name} tile must be auto \
                    or a power of two from 32 through {maximum}"
                ));
            }
        }
        Ok(Self {
            qk_tile,
            pv_tile,
            fused: false,
        })
    }

    /// Parses both hidden CLI requests with the same validation as library callers.
    pub fn parse(qk: &str, pv: &str) -> Result<Self, String> {
        if qk == "fused" {
            if pv != "auto" {
                return Err(
                    "fused FP8 attention cannot take a PV tile override".to_owned()
                );
            }
            return Ok(Self {
                fused: true,
                ..Self::default()
            });
        }
        let value = |name: &str, s: &str| {
            if s == "auto" {
                Ok(None)
            } else {
                s.parse::<usize>().map(Some).map_err(|_| {
                    format!(
                        "invalid FP8 decode attention {name} tile {s:?}; \
                         expected auto or SIZE"
                    )
                })
            }
        };
        Self::new(value("QK", qk)?, value("PV", pv)?)
    }

    /// Returns the exact requested context tile; None retains automatic selection.
    pub fn qk_tile(self) -> Option<usize> {
        self.qk_tile
    }

    /// Returns requested output features per PV block, independent of QK tokens.
    pub fn pv_tile(self) -> Option<usize> {
        self.pv_tile
    }

    /// Applies the shared context-token tile when QK has no hidden override.
    /// Engine/loader preflight calls this only for FP8, before device allocation.
    /// An explicit 64 can select a tile on hardware without an automatic profile.
    /// PV counts features and is deliberately independent of this token setting.
    pub fn with_attention_block_size(
        mut self,
        size: Option<super::AttentionBlockSize>,
    ) -> Self {
        self.qk_tile = self.qk_tile.or(size.map(|s| s.tokens()));
        self
    }

    /// Identifies a real override for dtype/device/family preflight. Explicit auto
    /// remains omission-equivalent and does not turn BF16 into an FP8 request.
    pub fn is_explicit(self) -> bool {
        self.fused || self.qk_tile.is_some() || self.pv_tile.is_some()
    }

    /// The uncoupled single-kernel attention path selected by `qk=fused`.
    pub(crate) fn is_fused(self) -> bool {
        self.fused
    }

    /// Resolves once per prepared geometry. Explicit tiles opt into the parallel
    /// implementation even on unmeasured GPUs; any automatic axis starts from the
    /// current measured geometry preference. The caller handles missing profiles
    /// and the explicit fused selection before capture.
    pub(crate) fn resolve(
        self,
        capability: (i32, i32),
        heads: usize,
        kv: usize,
        dim: usize,
        capacity: usize,
    ) -> Option<DecodeAttentionProfile> {
        if self.fused {
            return None;
        }
        if !self.is_explicit() {
            // The staged operator accepts arbitrary cache lengths. Keep its
            // measured tile selection at the largest calibrated bucket.
            let tile_reference = capacity.clamp(256, 8192).next_power_of_two();
            return DecodeAttentionProfile::measured(
                capability,
                heads,
                kv,
                dim,
                tile_reference,
            );
        }
        let base = DecodeAttentionProfile::tuning_default(kv, dim, capacity);
        Some(
            DecodeAttentionProfile::new(
                self.qk_tile.map_or(base.context_tile(), |n| n as i32),
                self.pv_tile.map_or(base.feature_tile(), |n| n as i32),
            )
            .expect("validated FP8 attention tiles"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shared token tiles force QK even at the default size on unmeasured GPUs;
    /// hidden numeric QK wins and PV remains independent.
    #[test]
    fn shared_context_tiles_preserve_omission_and_hidden_override_precedence() {
        use crate::AttentionBlockSize;
        let auto = Fp8DecodeAttentionConfig::default();
        assert_eq!(auto.with_attention_block_size(None), auto);
        for size in [
            AttentionBlockSize::Tokens32,
            AttentionBlockSize::Tokens64,
            AttentionBlockSize::Tokens128,
            AttentionBlockSize::Tokens256,
        ] {
            let common = auto.with_attention_block_size(Some(size));
            let profile = common.resolve((9, 0), 16, 4, 256, 8192).unwrap();
            assert_eq!(profile.context_tile() as usize, size.tokens());
            assert_eq!(profile.feature_tile(), 32);
            let hidden = Fp8DecodeAttentionConfig::parse("512", "128")
                .unwrap()
                .with_attention_block_size(Some(size));
            assert_eq!(hidden.qk_tile(), Some(512));
            assert_eq!(hidden.pv_tile(), Some(128));
        }
    }

    /// Automatic lookup covers measured geometry. One explicit axis selects the
    /// same implementation while retaining the default on the other axis.
    #[test]
    fn resolves_independent_attention_tiles_without_hiding_explicit_requests() {
        let auto = Fp8DecodeAttentionConfig::default();
        assert_eq!(
            auto,
            Fp8DecodeAttentionConfig::parse("auto", "auto").unwrap()
        );
        assert!(auto.resolve((9, 0), 16, 4, 256, 8192).is_none());
        assert_eq!(
            auto.resolve((12, 0), 16, 4, 256, 8192).unwrap().to_string(),
            "64,32"
        );
        for gpu in [(9, 0), (10, 3), (12, 0)] {
            let q = Fp8DecodeAttentionConfig::parse("256", "auto").unwrap();
            assert_eq!(
                q.resolve(gpu, 16, 4, 256, 8192).unwrap().to_string(),
                "256,32"
            );
            let p = Fp8DecodeAttentionConfig::parse("auto", "128").unwrap();
            assert_eq!(
                p.resolve(gpu, 16, 2, 256, 2048).unwrap().to_string(),
                "64,128"
            );
        }
        for (q, p) in [
            ("0", "32"),
            ("16", "64"),
            ("33", "64"),
            ("16384", "64"),
            ("64", "256"),
            ("bad", "auto"),
            ("auto", ""),
        ] {
            assert!(Fp8DecodeAttentionConfig::parse(q, p).is_err());
        }
    }
}
