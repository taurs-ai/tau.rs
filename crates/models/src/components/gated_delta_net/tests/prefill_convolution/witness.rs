use super::*;

/// Replays eight measured first-continuation channels from the 27B BF16 H200
/// control at position 1536 (case-09-1536). The one-token fallback and two-token
/// filter agree with the native decode store and preserve the raw history.
#[test]
fn prefill_convolution_matches_27b_first_continuation_witnesses() {
    /// Each field stores the observed BF16 bits for one channel's causal window,
    /// filter, or activated decode result. The test reuses the window on both
    /// devices and checks the first output independently of the tail length.
    struct Witness {
        channel: usize,
        current: u16,
        history: [u16; 4],
        filter: [u16; 4],
        decode: u16,
    }

    // Retained H200 convolution.json SHA-256:
    // e6496e01b65ab9e02d794937eb36c5f3811f85d0afecbf1841ce8bdb3f9e583e
    let witnesses = [
        Witness {
            channel: 8312,
            current: 0xc12a,
            history: [0xc0cf, 0xc15b, 0xc0c1, 0xc186],
            filter: [0xbc14, 0xbcd6, 0xbdc2, 0xbe67],
            decode: 0x4087,
        },
        Witness {
            channel: 3997,
            current: 0xc12e,
            history: [0xc0f9, 0xc117, 0xc124, 0xc145],
            filter: [0xbc4a, 0xbcfa, 0xbe23, 0xbd08],
            decode: 0x4025,
        },
        Witness {
            channel: 3631,
            current: 0xc09e,
            history: [0xc07f, 0xc113, 0x3f4c, 0xc0f6],
            filter: [0x3d83, 0x3d54, 0xbef2, 0x3d43],
            decode: 0x402d,
        },
        Witness {
            channel: 8183,
            current: 0xc0b6,
            history: [0xc0ce, 0xc0f1, 0xc11b, 0xc0ac],
            filter: [0xbcc4, 0xbd62, 0xbe2f, 0xbe10],
            decode: 0x400f,
        },
        Witness {
            channel: 10087,
            current: 0xc17d,
            history: [0xc181, 0xc184, 0xc11c, 0xc18e],
            filter: [0xbd2b, 0xbdb2, 0x3d57, 0xbe3f],
            decode: 0x405d,
        },
        Witness {
            channel: 3694,
            current: 0x410c,
            history: [0x40b1, 0x413a, 0x4107, 0x4144],
            filter: [0x3c9c, 0x3d32, 0x3e32, 0x3cf1],
            decode: 0x4035,
        },
        Witness {
            channel: 3670,
            current: 0x4094,
            history: [0x3f40, 0x40b3, 0x3e61, 0x40dd],
            filter: [0x3bf6, 0xbeb0, 0x3e9d, 0x3dc9],
            decode: 0x4017,
        },
        Witness {
            channel: 8136,
            current: 0xc13f,
            history: [0xc114, 0xc14a, 0xc111, 0xc184],
            filter: [0xbccd, 0xbd1f, 0xbd81, 0xbe27],
            decode: 0x4064,
        },
    ];
    for device in [Device::Cpu, Device::new_cuda(0).unwrap()] {
        for witness in &witnesses {
            let tensor = |bits: [u16; 4]| {
                Tensor::from_vec(bits.map(bf16::from_bits).to_vec(), (1, 1, 4), &device)
                    .unwrap()
            };
            let history = tensor(witness.history);
            let weight = tensor(witness.filter);
            let current = bf16::from_bits(witness.current);
            for data in [vec![current], vec![current, bf16::ZERO]] {
                let tokens = data.len();
                let input = Tensor::from_vec(data, (1, 1, tokens), &device).unwrap();
                let (output, next) = convolution::forward(
                    &input,
                    &weight,
                    Some(&history),
                    Activation::Silu,
                    true,
                )
                .unwrap();
                let actual = output.flatten_all().unwrap().to_vec1::<bf16>().unwrap();
                assert_eq!(
                    actual[0].to_bits(),
                    witness.decode,
                    "channel {}",
                    witness.channel
                );
                let raw = Tensor::cat(&[&history, &input], 2).unwrap();
                assert_tensor_exact(&next, &raw.narrow(2, tokens, 4).unwrap());
            }
        }
    }
}
