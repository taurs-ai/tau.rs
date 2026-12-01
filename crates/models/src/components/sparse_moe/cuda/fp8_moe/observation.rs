//! Test-only snapshots of actual grouped buffers; no production readbacks.
use super::*;
use crate::test_support::tensor_capture::Value;
use std::collections::BTreeMap;

impl Fp8MoeRunner {
    /// Canonicalize actual computed intermediates by token/rank, without rerunning
    /// any projection. Padded row order may vary; slot identity and coverage may
    /// not. Headers and per-expert CTA counters prove both grouped launches ran.
    pub(in crate::components) fn snapshot(
        &self,
        tokens: usize,
        decode: bool,
    ) -> Result<BTreeMap<String, Value>> {
        let owner = if decode { &self.decode } else { &self.prefill };
        let owner = owner.lock().unwrap();
        let w = owner.as_ref().unwrap();
        let stream = self.weights[0].device().as_cuda_device()?.cuda_stream();
        let routes = stream.clone_dtoh(&w.routes).map_err(candle::Error::wrap)?;
        let receipt = stream
            .clone_dtoh(&w.receipts)
            .map_err(candle::Error::wrap)?;
        // Decode initializes only status; unused prefill metadata is not read.
        let meta = if decode {
            let status = stream
                .clone_dtoh(&w.meta.slice(512..513))
                .map_err(candle::Error::wrap)?;
            let mut meta = vec![0i32; 514];
            meta[512] = status[0];
            meta
        } else {
            stream.clone_dtoh(&w.meta).map_err(candle::Error::wrap)?
        };
        assert_eq!(meta[512], 0, "invalid grouped FP8 dispatch");
        let assignments = tokens * 8;
        let (slots, tiles) = if decode {
            (
                (0..8).collect::<Vec<i32>>(),
                routes[..8].iter().map(|v| *v as i32).collect::<Vec<_>>(),
            )
        } else {
            let padded = meta[513] as usize;
            let slots = stream.clone_dtoh(&w.slots).map_err(candle::Error::wrap)?;
            let tiles = stream.clone_dtoh(&w.tiles).map_err(candle::Error::wrap)?;
            (slots[..padded].to_vec(), tiles[..padded / 16].to_vec())
        };
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        for row in routes[..tokens * 16].chunks_exact(16) {
            ids.extend_from_slice(&row[..8]);
            weights.extend_from_slice(&row[8..]);
        }
        let mut counts = [0usize; 256];
        for id in &ids {
            counts[*id as usize] += 1;
        }
        for (stage, n) in [self.intermediate * 2, self.hidden].into_iter().enumerate() {
            let r = &receipt[stage * 6..stage * 6 + 6];
            assert_eq!(r[0], 0x46503847);
            assert_eq!(r[1] as usize, tokens);
            assert_eq!(r[2] as usize, stage);
            assert_eq!(r[4], u32::from(decode));
            assert_eq!(r[5] as usize, w.capacity);
            for (expert, count) in counts.iter().enumerate() {
                let groups = if decode {
                    usize::from(*count > 0)
                } else {
                    count.div_ceil(16)
                };
                assert_eq!(
                    receipt[12 + stage * 256 + expert] as usize,
                    groups * n.div_ceil(r[3] as usize),
                    "expert {expert} stage {stage}"
                );
            }
        }
        let mut result = BTreeMap::new();
        let mut add = |name: &str, shape: Vec<usize>, values: Vec<f32>| {
            result.insert(name.to_owned(), Value::Host { shape, values });
        };
        add("ids", vec![tokens, 8], ids);
        add("weights", vec![tokens, 8], weights);
        add(
            "dispatch-slots",
            vec![slots.len()],
            slots.iter().map(|v| *v as f32).collect(),
        );
        add(
            "dispatch-experts",
            vec![tiles.len()],
            tiles.iter().map(|v| *v as f32).collect(),
        );
        for (name, width, buffer) in [
            ("gate_up", 2 * self.intermediate, &w.projected),
            ("activation", self.intermediate, &w.activated),
        ] {
            let data = stream.clone_dtoh(buffer).map_err(candle::Error::wrap)?;
            let mut canonical = vec![0f32; assignments * width];
            let mut seen = vec![false; assignments];
            for (physical, slot) in slots.iter().enumerate() {
                if *slot < 0 || *slot as usize >= assignments {
                    continue;
                }
                let slot = *slot as usize;
                assert!(!std::mem::replace(&mut seen[slot], true), "duplicate slot");
                for col in 0..width {
                    canonical[slot * width + col] =
                        data[physical * width + col].to_f32();
                }
            }
            assert!(seen.iter().all(|v| *v), "omitted contribution slot");
            add(name, vec![tokens, 8, width], canonical);
        }
        let data = stream
            .clone_dtoh(&w.contributions)
            .map_err(candle::Error::wrap)?;
        add(
            "weighted_down",
            vec![tokens, 8, self.hidden],
            data[..assignments * self.hidden]
                .iter()
                .map(|v| v.to_f32())
                .collect(),
        );
        add(
            "down",
            vec![tokens, 8, self.hidden],
            stream
                .clone_dtoh(&w.diagnostic_down)
                .map_err(candle::Error::wrap)?[..assignments * self.hidden]
                .to_vec(),
        );
        let mut headers = Vec::new();
        for row in receipt[..12].chunks_exact(6) {
            headers.extend([(row[0] >> 16) as f32, (row[0] & 0xffff) as f32]);
            headers.extend(row[1..].iter().map(|v| *v as f32));
        }
        add("headers", vec![2, 7], headers);
        add(
            "coverage",
            vec![2, 256],
            receipt[12..].iter().map(|v| *v as f32).collect(),
        );
        Ok(result)
    }

    /// Observe capacity, total scratch and one storage identity outside timing.
    /// Repeated short calls must retain this allocation after a longer prefill.
    pub(in crate::components) fn workspace_info(
        &self,
        decode: bool,
    ) -> Option<(usize, usize, usize, u64)> {
        let owner = if decode { &self.decode } else { &self.prefill };
        let owner = owner.lock().unwrap();
        owner.as_ref().map(|w| {
            let stream = self.weights[0]
                .device()
                .as_cuda_device()
                .unwrap()
                .cuda_stream();
            let (pointer, guard) = w.projected.device_ptr(&stream);
            let info = (w.tokens, w.capacity, w.bytes(), pointer);
            drop(guard);
            info
        })
    }
    /// Publish canonical computed stages and device evidence for the existing
    /// block checker. Full-model gates compare layer values; this detailed stage
    /// view separately proves physical expert scheduling and numerical boundaries.
    pub(super) fn observe(&self, tokens: usize, decode: bool) -> Result<()> {
        use crate::test_support::tensor_capture as capture;
        let mut snapshot = self.snapshot(tokens, decode)?;
        for name in ["ids", "weights"] {
            let Value::Host { shape, values } = snapshot.remove(name).unwrap() else {
                unreachable!()
            };
            capture::host(name, shape, values);
        }
        let Value::Host {
            values: headers, ..
        } = &snapshot["headers"]
        else {
            unreachable!()
        };
        let mut native = Vec::new();
        for row in headers.chunks_exact(7) {
            native.push((((row[0] as u32) << 16) | row[1] as u32) as f32);
            native.extend_from_slice(&row[2..]);
        }
        assert_eq!(native.len(), 12);
        capture::host("fp8-moe-kernels", vec![2, 6], native);
        for (name, value) in snapshot {
            let Value::Host { shape, values } = value else {
                unreachable!()
            };
            capture::host(&format!("fp8-moe-grouped-{name}"), shape, values);
        }
        Ok(())
    }
}
