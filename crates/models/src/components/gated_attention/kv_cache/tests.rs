use super::*;

fn cache(device: &Device, dtype: DType, heads: usize, dim: usize) -> KvCache {
    KvCache {
        prefer_paged: false,
        generation_aligned: false,
        generation_paged: false,
        decode_pages_active: false,
        decode_pages: None,
        paged: false,
        prefill_pages: None,
        buffers: None,
        transposed_keys: false,
        prefer_transposed_keys: device.is_cuda() && dtype == DType::BF16,
        len: 0,
        request_limit: None,
        num_heads: heads,
        head_dim: dim,
        max_len: 17,
        dtype,
        device: device.clone(),
    }
}

#[test]
fn paged_reservation_uses_its_own_capacity_above_the_trial_limit() {
    let mut cache = cache(&Device::Cpu, DType::BF16, 2, 256);
    cache.max_len = 8192;
    cache.reserve_decode(6000, true).unwrap();
    assert_eq!(cache.capacity(), 8192);
    assert!(cache.prefill_pages.is_none());
    cache.reset();
    cache.prefer_paged = true;
    cache.reserve_decode(5001, false).unwrap();
    assert_eq!(cache.capacity(), 8192);
    assert_eq!(cache.prefill_pages.as_ref().unwrap().1.dims()[2], 5056);
    assert_eq!(cache.request_limit, Some(5001));
}

#[test]
fn generation_handoff_preserves_live_kv_for_both_prefill_layouts() {
    for paged in [false, true] {
        let mut cache = cache(&Device::Cpu, DType::F32, 2, 8);
        cache.max_len = 256;
        cache.prefer_paged = paged;
        cache.generation_aligned = true;
        cache.generation_paged = true;
        cache.reserve(67).unwrap();
        assert_eq!(cache.capacity(), 128);
        assert_eq!(cache.request_limit, Some(67));
        let input = chunk(&cache, 1, 65, 1);
        let value = (&input + 1.).unwrap();
        if paged {
            let pack = |t: &Tensor| {
                t.pad_with_zeros(2, 0, 63)?
                    .reshape((2, 2, 64, 8))?
                    .transpose(0, 1)?
                    .contiguous()?
                    .reshape((1, 2, 128, 8))
            };
            let (key, values) = cache.prefill_pages.as_ref().unwrap();
            key.slice_set(&pack(&input).unwrap(), 2, 0).unwrap();
            values.slice_set(&pack(&value).unwrap(), 2, 0).unwrap();
            cache.len = 65;
        } else {
            cache.append(&input, &value, 0).unwrap();
        }
        let (k, v) = cache.decode_buffers().unwrap();
        let (key_id, value_id) = (k.id(), v.id());
        cache.publish_decode_prefix().unwrap();
        assert!(cache.decode_pages_active);
        let (key, values) = cache.prefix().unwrap();
        for (actual, expected) in [(&key, &input), (&values, &value)] {
            assert_eq!(
                actual.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                expected.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
        }
        cache.reset();
        cache.reserve(66).unwrap();
        let (k, v) = cache.decode_buffers().unwrap();
        assert_eq!((k.id(), v.id()), (key_id, value_id));
        assert!(!cache.decode_pages_active);
        assert_eq!(cache.len, 0);
    }
}

#[test]
fn startup_limit_bounds_reservation_growth_and_survives_release() {
    let mut c = cache(&Device::Cpu, DType::F32, 2, 8);
    assert!(c.set_capacity_limit(0).is_err());
    c.set_capacity_limit(6).unwrap();
    assert!(c.reserve(7).is_err());
    c.reserve(6).unwrap();
    assert!(c.set_capacity_limit(4).is_err());
    c.release();
    assert!(c.buffers.is_none());
    assert_eq!(c.max_len, 6);
    let x = chunk(&c, 1, 3, 0);
    c.append(&x, &x, 0).unwrap();
    assert_eq!(c.capacity(), 4);
    c.append(&x, &x, 3).unwrap();
    assert_eq!(c.capacity(), 6);
    assert!(c.append(&x, &x, 6).is_err());
    c.reset();
    assert!(c.reserve(7).is_err());
}

pub(in super::super) fn values(t: &Tensor) -> Vec<f32> {
    t.flatten_all()
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1()
        .unwrap()
}

pub(in super::super) fn exact(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    for (a, b) in values(a).into_iter().zip(values(b)) {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

pub(in super::super) fn patterned(
    shape: &[usize],
    phase: usize,
    dtype: DType,
    device: &Device,
) -> Tensor {
    let data = (0..shape.iter().product())
        .map(|i| (((i * 13 + phase) % 67) as f32 - 33.0) / 64.0)
        .collect::<Vec<_>>();
    Tensor::from_vec(data, shape, device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// Projection-like chunks are strided, as in real multi-token prefill.
fn chunk(c: &KvCache, batch: usize, tokens: usize, phase: usize) -> Tensor {
    patterned(
        &[batch, tokens, c.num_heads, c.head_dim],
        phase,
        c.dtype,
        &c.device,
    )
    .transpose(1, 2)
    .unwrap()
}

#[test]
fn reserved_append_validates_before_writing_and_publishes_after_success() {
    for transposed in [false, true] {
        let mut c = cache(&Device::Cpu, DType::F32, 2, 8);
        assert!(
            c.append_reserved(2, 0, |_, _| -> CandleResult<()> {
                panic!("unreserved append called its writer")
            })
            .is_err()
        );
        c.reserve(5).unwrap();
        c.transposed_keys = transposed;
        for (rows, offset) in [(2, 1), (6, 0)] {
            assert!(
                c.append_reserved(rows, offset, |_, _| -> CandleResult<()> {
                    panic!("invalid append called its writer")
                })
                .is_err()
            );
        }
        assert!(
            c.append_reserved(2, 0, |_, _| -> CandleResult<()> {
                candle::bail!("injected append failure")
            })
            .is_err()
        );
        assert_eq!(c.len, 0);
        c.append_reserved(2, 0, |key, value| {
            assert_eq!(key.dims(), [1, 2, 2, 8]);
            assert_eq!(value.dims(), key.dims());
            assert_eq!(key.stride()[2..], if transposed { [1, 5] } else { [8, 1] });
            assert_eq!(value.stride()[2..], [8, 1]);
            Ok(())
        })
        .unwrap();
        c.append_reserved(3, 2, |key, value| {
            assert_eq!(key.dims()[2], 3);
            assert_eq!(key.layout().start_offset(), if transposed { 2 } else { 16 });
            assert_eq!(value.layout().start_offset(), 16);
            Ok(())
        })
        .unwrap();
        assert_eq!(c.prefix().unwrap().0.dims()[2], 5);
        c.reset();
        c.reserve(3).unwrap();
        assert!(!c.has_reserved_slots(4));
        c.append_reserved(3, 0, |_, _| Ok(())).unwrap();
        assert_eq!(c.len, 3);
    }
}

fn append_reference(cache: &mut Option<Tensor>, input: &Tensor) {
    *cache = Some(match cache {
        Some(old) => Tensor::cat(&[&*old, input], 2).unwrap(),
        None => input.copy().unwrap(),
    });
}

fn check_reserved_chunks(device: &Device, dtype: DType) {
    // Includes Qwen3.5-4B's real KV shape, plus a small shape for readable
    // failures.
    for (heads, dim) in [(2, 8), (4, 256)] {
        let mut c = cache(device, dtype, heads, dim);
        c.reserve(17).unwrap();
        let (key, value) = c.buffers.as_ref().unwrap();
        let ids = (key.id(), value.id());
        assert!(values(key).iter().all(|&x| x == 0.0));
        assert!(values(value).iter().all(|&x| x == 0.0));
        let (mut rk, mut rv) = (None, None);
        for tokens in [3, 1, 5, 8] {
            let k = chunk(&c, 1, tokens, c.len);
            let v = chunk(&c, 1, tokens, 23 + c.len);
            append_reference(&mut rk, &k);
            append_reference(&mut rv, &v);
            c.append(&k, &v, c.len).unwrap();
            let (k, v) = c.prefix().unwrap();
            exact(&k, rk.as_ref().unwrap());
            exact(&v, rv.as_ref().unwrap());
            // Exercise both the no-expansion fallback and the production 4B/27B
            // repetition factors. Capacity strides must never expose padding.
            for groups in [1, 4, 6] {
                let repeated =
                    candle_transformers::utils::repeat_kv(k.clone(), groups).unwrap();
                let expected = candle_transformers::utils::repeat_kv(
                    rk.as_ref().unwrap().clone(),
                    groups,
                )
                .unwrap();
                exact(
                    &repeated.contiguous().unwrap(),
                    &expected.contiguous().unwrap(),
                );
            }
            let (key, value) = c.buffers.as_ref().unwrap();
            assert_eq!((key.id(), value.id()), ids);
            assert_eq!(c.capacity(), 17);
        }
    }
}

#[test]
fn reserved_chunks_match_concatenation_cpu() {
    check_reserved_chunks(&Device::Cpu, DType::F32);
}

#[test]
fn reserved_chunks_match_concatenation_cuda_bf16() {
    check_reserved_chunks(&Device::new_cuda(0).unwrap(), DType::BF16);
}

fn check_growth(device: &Device, dtype: DType) {
    let mut c = cache(device, dtype, 2, 8);
    let (mut rk, mut rv) = (None, None);
    let mut previous = None;
    for pos in 0..17 {
        let k = chunk(&c, 2, 1, pos);
        let v = chunk(&c, 2, 1, pos + 19);
        append_reference(&mut rk, &k);
        append_reference(&mut rv, &v);
        c.append(&k, &v, pos).unwrap();
        assert_eq!(c.capacity(), (pos + 1).next_power_of_two().min(17));
        let (key, value) = c.buffers.as_ref().unwrap();
        let current = (c.capacity(), key.id(), value.id());
        if let Some((cap, k_id, v_id)) = previous {
            if cap == current.0 {
                assert_eq!((current.1, current.2), (k_id, v_id));
            } else {
                assert_ne!((current.1, current.2), (k_id, v_id));
            }
        }
        previous = Some(current);
        let (k, v) = c.prefix().unwrap();
        exact(&k, rk.as_ref().unwrap());
        exact(&v, rv.as_ref().unwrap());
    }
    let k = chunk(&c, 2, 1, 9);
    assert!(c.append(&k, &k, 17).is_err());
    c.reset();
    c.reserve(4).unwrap(); // Idle batch change releases the old batch-two storage.
    let k = chunk(&c, 1, 4, 1);
    c.append(&k, &k, 0).unwrap();
    exact(&c.prefix().unwrap().0, &k);
}

#[test]
fn geometric_growth_preserves_prefix_cpu() {
    check_growth(&Device::Cpu, DType::F32);
}

#[test]
fn geometric_growth_preserves_prefix_cuda_bf16() {
    check_growth(&Device::new_cuda(0).unwrap(), DType::BF16);
}

#[test]
fn rejected_appends_preserve_visible_state() {
    let mut c = cache(&Device::Cpu, DType::F32, 2, 8);
    assert!(c.reserve(0).is_err());
    assert!(c.reserve(18).is_err());
    c.reserve(8).unwrap();
    let k = chunk(&c, 1, 2, 3);
    c.append(&k, &k, 0).unwrap();
    assert!(c.reserve(9).is_err());
    for offset in [0, 1, 3, usize::MAX] {
        assert!(c.append(&k, &k, offset).is_err());
    }
    let bad_shape = Tensor::zeros((1, 1, 2, 8), DType::F32, &Device::Cpu).unwrap();
    assert!(c.append(&k, &bad_shape, 2).is_err());
    assert!(c.append(&k, &k.to_dtype(DType::F64).unwrap(), 2).is_err());
    assert!(
        c.append(&chunk(&c, 2, 1, 0), &chunk(&c, 2, 1, 0), 2)
            .is_err()
    );
    assert!(
        c.append(&chunk(&c, 1, 7, 0), &chunk(&c, 1, 7, 0), 2)
            .is_err()
    );
    assert_eq!(c.len, 2);
    exact(&c.prefix().unwrap().0, &k);
    exact(&c.prefix().unwrap().1, &k);
    c.reset();
    let id = c.buffers.as_ref().unwrap().0.id();
    c.reserve(3).unwrap();
    assert_eq!(c.capacity(), 8);
    assert_eq!(c.buffers.as_ref().unwrap().0.id(), id);
    assert!(
        c.append(&chunk(&c, 1, 4, 0), &chunk(&c, 1, 4, 0), 0)
            .is_err()
    );
    // The old bytes remain allocated, but an empty request cannot see them.
    assert!(values(&c.prefix().unwrap().0).is_empty());
}

#[test]
fn transposed_cache_grows_and_reuses_storage_across_layout_changes() {
    let device = Device::new_cuda(0).unwrap();
    let mut c = cache(&device, DType::BF16, 4, 256);
    c.max_len = 1024;
    let (mut rk, mut rv) = (None, None);
    for tokens in [257, 256] {
        let k = chunk(&c, 1, tokens, c.len);
        let v = chunk(&c, 1, tokens, c.len + 31);
        append_reference(&mut rk, &k);
        append_reference(&mut rv, &v);
        c.append(&k, &v, c.len).unwrap();
        assert!(c.transposed_keys);
        exact(&c.prefix().unwrap().0, rk.as_ref().unwrap());
        exact(&c.prefix().unwrap().1, rv.as_ref().unwrap());
    }
    assert_eq!(c.capacity(), 1024);
    let ids = {
        let (k, v) = c.buffers.as_ref().unwrap();
        (k.id(), v.id())
    };
    for budget in [32, 768, 32] {
        c.reset();
        c.reserve(budget).unwrap();
        assert_eq!(c.transposed_keys, budget >= GROUPED_DECODE_MIN_CONTEXT);
        let k = chunk(&c, 1, 3, budget);
        c.append(&k, &k, 0).unwrap();
        exact(&c.prefix().unwrap().0, &k);
        exact(&c.prefix().unwrap().1, &k);
        let (key, value) = c.buffers.as_ref().unwrap();
        assert_eq!((key.id(), value.id()), ids);
    }
}
