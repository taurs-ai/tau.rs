use super::*;

#[test]
fn legacy_bf16_producer_uses_only_measured_geometry() {
    use crate::GdnPrefillWarps as W;
    let mut cfg = GatedDeltaNetConfig {
        hidden_size: 2048,
        num_key_heads: 16,
        num_value_heads: 32,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_size: 4,
        norm_eps: 1e-6,
        conv_activation: Activation::Silu,
        gate_activation: Activation::Silu,
    };
    let bf16 = GdnPrecision::default();
    for hidden in [2048, 2560] {
        cfg.hidden_size = hidden;
        assert!(legacy_bf16_producer_profile(
            (12, 0),
            36,
            &cfg,
            bf16,
            W::Two
        ));
    }
    for (capability, sms, warps) in [
        ((9, 0), 132, W::Two),
        ((10, 3), 148, W::Two),
        ((12, 0), 35, W::Two),
        ((12, 0), 36, W::One),
        ((12, 0), 36, W::Four),
    ] {
        assert!(!legacy_bf16_producer_profile(
            capability, sms, &cfg, bf16, warps
        ));
    }
    for precision in [
        GdnPrecision {
            fp8_weights: true,
            ..bf16
        },
        GdnPrecision {
            bf16_convolution_products: true,
            ..bf16
        },
    ] {
        assert!(!legacy_bf16_producer_profile(
            (12, 0),
            36,
            &cfg,
            precision,
            W::Two
        ));
    }
    cfg.hidden_size = 4096;
    assert!(!legacy_bf16_producer_profile(
        (12, 0),
        36,
        &cfg,
        bf16,
        W::Two
    ));
    cfg.hidden_size = 2560;
    cfg.num_value_heads = 48;
    assert!(!legacy_bf16_producer_profile(
        (12, 0),
        36,
        &cfg,
        bf16,
        W::Two
    ));
    cfg.num_value_heads = 32;
    cfg.key_head_dim = 64;
    assert!(!legacy_bf16_producer_profile(
        (12, 0),
        36,
        &cfg,
        bf16,
        W::Two
    ));
    cfg.key_head_dim = 128;
    cfg.conv_kernel_size = 3;
    assert!(!legacy_bf16_producer_profile(
        (12, 0),
        36,
        &cfg,
        bf16,
        W::Two
    ));
}

#[test]
fn block_prefill_uses_only_the_measured_dense_gpu_geometry() {
    assert!(block_profile((12, 0), 36, 2560, (16, 32)));
    for (cap, sms, hidden, heads) in [
        ((9, 0), 36, 2560, (16, 32)),
        ((10, 3), 36, 2560, (16, 32)),
        ((12, 0), 35, 2560, (16, 32)),
        ((12, 0), 36, 2048, (16, 32)),
        ((12, 0), 36, 2560, (32, 32)),
    ] {
        assert!(!block_profile(cap, sms, hidden, heads));
    }
}

#[test]
fn recurrence_policy_shares_selection_and_preserves_qualified_scope() {
    use crate::GdnPrefillWarps as W;
    for fp8 in [false, true] {
        for hidden in [2048, 2560] {
            for request in [W::Auto, W::One, W::Two, W::Four, W::Eight] {
                assert_eq!(
                    recurrence_warp_profile(
                        request,
                        fp8,
                        (12, 0),
                        36,
                        hidden,
                        (16, 32)
                    ),
                    if request == W::Auto { W::Two } else { request }
                );
            }
        }
        for (capability, sms, hidden, heads) in [
            ((9, 0), 132, 2560, (16, 32)),
            ((10, 3), 148, 2048, (16, 32)),
            ((12, 0), 32, 2560, (16, 32)),
            ((12, 0), 36, 5120, (16, 32)),
            ((12, 0), 36, 2560, (16, 48)),
        ] {
            assert_eq!(
                recurrence_warp_profile(W::Auto, fp8, capability, sms, hidden, heads),
                W::Auto
            );
            assert_eq!(
                recurrence_warp_profile(W::Eight, fp8, capability, sms, hidden, heads),
                W::Eight
            );
        }
    }
}

#[test]
fn projected_prefill_policy_preserves_unmeasured_fallbacks() {
    assert!(projected_prefill_profile((12, 0), (16, 32)));
    for capability in [(9, 0), (10, 0), (10, 3), (12, 1)] {
        assert!(!projected_prefill_profile(capability, (16, 32)));
    }
    for heads in [(0, 0), (1, 1), (16, 48), (32, 64)] {
        assert!(!projected_prefill_profile((12, 0), heads));
    }
    assert!(
        !GatedDeltaNet::qualified_projected_prefill(&Device::Cpu, (16, 32),).unwrap()
    );
}
