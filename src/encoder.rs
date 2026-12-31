//! Full-context graph for the pinned Vietnamese Zapformer only.
//! Constants above SPLIT stay resident. Scratch below it is reused in
//! command order. Each dispatch has a compute dependency on the previous one.
use crate::gpu::Gpu;
use std::collections::HashMap;
use tinyasr::{Linear, zapformer::*};
// 48 MiB scratch, followed by 80 MiB for resident tensors. For this exact
// model and every supported length (9..=2607), the largest allocation path
// uses 12,173,376 words (front end); attention uses at most 11,653,504.
const SPLIT: usize = 12 * 1024 * 1024;
const WINDOW_WORDS: usize = 2 * 1024 * 1024; // at most 8 MiB of im2col
const BASIS_WORDS_PER_LAG: usize = 128;
const BASIS: usize = 1300; // largest padded time axis: ((2607 - 7) / 2)
fn bits(v: f32) -> usize {
    v.to_bits() as usize
}
fn pack_nibbles(c: [i8; 8]) -> Option<u32> {
    if c.iter().any(|&q| q as u8 & 15 != 0) {
        return None;
    }
    Some(u32::from_le_bytes(std::array::from_fn(|i| {
        (c[i] as u8 >> 4) | (c[i + 4] as u8 & 0xf0)
    })))
}
// Safety preconditions for all fixed-width shader operations, checked once per
// graph before the first command buffer is recorded. IrisEncoder holds shared
// references to this exact model and language embedding for its lifetime.
fn validate_shapes(z: &ZapEncoder) {
    let check = |l: &Linear, n, k, group| {
        assert_eq!(l.lab_shape(), (n, k, group), "incompatible projection");
        assert!(l.b.as_ref().is_none_or(|b| b.len() == n), "bias length");
    };
    let e = &z.embed;
    check(&e.c0, 16, 9, 0);
    check(&e.c1, 64, 144, 0);
    check(&e.c2, 128, 576, 0);
    check(&e.pw1, 384, 128, 0);
    check(&e.pw2, 128, 384, 0);
    check(&e.out, 256, 2432, 0);
    assert_eq!((e.dw_w.len(), e.dw_b.len()), (49 * 128, 128));
    let layouts = [
        (1, 256, 3, 1024, true),
        (2, 384, 4, 1536, true),
        (4, 512, 12, 1536, false),
        (2, 384, 4, 1536, true),
    ];
    for (st, (ds, d, layers, hidden, conv)) in z.stacks.iter().zip(layouts) {
        assert_eq!(
            (st.ds, st.dim, st.layers.len(), st.residual_scales.len()),
            (ds, d, layers, layers + 1),
            "incompatible stack"
        );
        check(&st.proj, d, 256 * ds, 0);
        check(&st.proj_t, 256 * ds, d, 0);
        for layer in &st.layers {
            let check_ff = |ff: &ZapFfn| {
                check(&ff.in_proj, hidden, d, 64);
                check(&ff.out_proj, d, hidden, 64);
            };
            check_ff(&layer.ff1);
            let at = &layer.attn;
            assert_eq!((at.heads, at.qd, at.pd, at.vd), (4, 48, 4, 64));
            assert_eq!((at.rel_w.len(), at.wm_w.len()), (4 * 4 * 128, 256));
            check(&at.qkp_in_proj, 400, d, 64);
            check(&at.vg_in_proj, 768, d, 64);
            check(&at.out_proj, d, 256, 64);
            assert_eq!((layer.conv.is_some(), layer.ff2.is_some()), (conv, conv));
            if let Some(c) = &layer.conv {
                assert_eq!(
                    (c.kernel, c.dim, c.dw_w.len(), c.wm_w.len()),
                    (31, d, 31 * d, d)
                );
                check(&c.in_proj, 2 * d, d, 64);
                check(&c.out_proj, d, d, 64);
            }
            if let Some(ff) = &layer.ff2 {
                check_ff(ff);
            }
        }
    }
}

#[cfg(test)]
mod packing_tests {
    use super::*;
    #[test]
    fn all_nibble_pairs_all_lanes_are_bit_exact() {
        for j in 0..4 {
            for lo in 0u8..16 {
                for hi in 0u8..16 {
                    let mut c = [0i8; 8];
                    c[j] = (lo << 4) as i8;
                    c[j + 4] = (hi << 4) as i8;
                    let w = pack_nibbles(c).unwrap();
                    assert_eq!(
                        ((w << 4) & 0xf0f0f0f0).to_le_bytes(),
                        std::array::from_fn(|i| c[i] as u8)
                    );
                    assert_eq!(
                        (w & 0xf0f0f0f0).to_le_bytes(),
                        std::array::from_fn(|i| c[i + 4] as u8)
                    );
                }
            }
        }
    }
    #[test]
    fn any_nonrepresentable_code_selects_lossless_int8() {
        for lane in 0..8 {
            for byte in 0u8..=255 {
                let mut c = [0i8; 8];
                c[lane] = byte as i8;
                assert_eq!(pack_nibbles(c).is_some(), byte & 15 == 0);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Weight {
    w: usize,
    b: usize,
    s: usize,
    k: usize,
    n: usize,
    group: usize,
    packed4: bool,
}
pub struct Graph {
    pub gpu: Gpu,
    top: usize,
    high: usize,
    end: usize,
    constants: HashMap<usize, usize>,
    weights: HashMap<usize, Weight>,
    basis: usize,
    prep_ns: u128,
}
impl Graph {
    pub fn new() -> Self {
        let mut gpu = Gpu::new();
        // The position basis is independent of the recording. Upload it once
        // in f64-derived upstream precision and select the needed lags on device.
        let table = angular_freq_basis(BASIS);
        gpu.upload(SPLIT, &table);
        Self {
            gpu,
            top: 0,
            high: 0,
            end: SPLIT + table.len(),
            constants: HashMap::new(),
            weights: HashMap::new(),
            basis: SPLIT,
            prep_ns: 0,
        }
    }
    fn alloc(&mut self, len: usize) -> usize {
        let a = self.top;
        self.top = self
            .top
            .checked_add(
                len.checked_next_multiple_of(64)
                    .expect("scratch alignment overflow"),
            )
            .expect("scratch offset overflow");
        assert!(self.top <= SPLIT, "encoder scratch limit {}", self.top);
        self.high = self.high.max(self.top);
        a
    }
    fn constant(&mut self, v: &[f32]) -> usize {
        let key = v.as_ptr() as usize;
        if let Some(&a) = self.constants.get(&key) {
            return a;
        }
        let a = self.end;
        self.gpu.upload(a, v);
        self.end += v.len();
        self.constants.insert(key, a);
        a
    }
    fn weight(&mut self, l: &Linear) -> Weight {
        // All Linear objects are owned by the one immutable resident model.
        let id = std::ptr::from_ref(l) as usize;
        if let Some(&w) = self.weights.get(&id) {
            return w;
        }
        let start = std::time::Instant::now();
        let (n, k, group) = l.lab_shape();
        let w = self.end;
        assert!(n % 16 == 0 && (group == 0 || group == 64));
        let mut s = 0;
        let mut packed4 = false;
        if group == 0 {
            // Transpose in stripes; don't materialize a second host FP32 matrix.
            for start_k in (0..k).step_by(64) {
                let size = 64.min(k - start_k);
                let mut stripe = vec![0.0; size * n];
                for j in 0..n {
                    for t in 0..size {
                        let (a, b) = l.lab_value(j, start_k + t);
                        stripe[t * n + j] = a as f32 * b;
                    }
                }
                self.gpu.upload(w + start_k * n, &stripe);
            }
            self.end += k * n;
        } else {
            assert_eq!(k % 64, 0);
            // Quant::at exposes scaled signed nibbles in the high half of i8.
            // Pack pairs of 4-tap words into the same four byte lanes. If a
            // true INT8 matrix needs any low bits, discard this speculative
            // representation and write lossless INT8 instead.
            packed4 = true;
            'pack: for g in 0..k / 64 {
                let mut stripe = vec![0u32; 8 * n];
                for j in 0..n {
                    for t in 0..8 {
                        let codes = std::array::from_fn(|i| l.lab_value(j, g * 64 + t * 8 + i).0);
                        if let Some(word) = pack_nibbles(codes) {
                            stripe[t * n + j] = word;
                        } else {
                            packed4 = false;
                            break 'pack;
                        }
                    }
                }
                self.gpu.write(w + g * 8 * n, &stripe);
            }
            if packed4 {
                self.end += k * n / 8;
            } else {
                for g in 0..k / 64 {
                    let mut stripe = vec![0u32; 16 * n];
                    for j in 0..n {
                        for t in 0..16 {
                            stripe[t * n + j] = u32::from_le_bytes(std::array::from_fn(|i| {
                                l.lab_value(j, g * 64 + t * 4 + i).0 as u8
                            }));
                        }
                    }
                    self.gpu.write(w + g * 16 * n, &stripe);
                }
                self.end += k * n / 4;
            }
            s = self.end;
            let mut scales = vec![0.; n];
            for g in 0..k / 64 {
                for (j, v) in scales.iter_mut().enumerate() {
                    *v = l.lab_value(j, 64 * g).1;
                }
                self.gpu.upload(s + g * n, &scales);
            }
            self.end += k * n / 64;
        }
        let b = self.end;
        if let Some(bias) = l.b.as_ref() {
            assert_eq!(bias.len(), n);
            self.gpu.upload(b, bias);
        } else {
            self.gpu.write(b, &vec![0; n]);
        }
        self.end += n;
        let info = Weight {
            w,
            b,
            s,
            k,
            n,
            group,
            packed4,
        };
        self.prep_ns += start.elapsed().as_nanos();
        self.weights.insert(id, info);
        info
    }
    fn flat(&mut self, name: &'static str, count: usize, args: &[usize]) {
        self.gpu.dispatch(
            name,
            [count.min(65536).div_ceil(128), count.div_ceil(65536), 1],
            args,
        );
    }
    fn op(&mut self, x: usize, y: usize, count: usize, mode: usize, d: usize, a: usize, b: usize) {
        self.flat("op", count, &[x, y, count, mode, d, a, b]);
    }
    fn linear(&mut self, l: &Linear, x: usize, m: usize, mode: usize, res: usize) -> usize {
        let y = self.alloc(m * l.n());
        self.linear_at(l, x, m, mode, res, y);
        y
    }
    fn linear_at(&mut self, l: &Linear, x: usize, m: usize, mode: usize, res: usize, y: usize) {
        let Weight {
            w,
            b,
            s,
            k,
            n,
            group,
            packed4,
        } = self.weight(l);
        assert!(x.checked_add(m * k).is_some_and(|z| z <= self.top));
        assert!(y.checked_add(m * n).is_some_and(|z| z <= self.top));
        if mode == 2 {
            assert!(res.checked_add(m * n).is_some_and(|z| z <= self.top));
        }
        if group == 0 {
            self.gpu.dispatch(
                "fp",
                [n / 16, m.div_ceil(16), 1],
                &[x, y, m, n, k, w, b, mode, res],
            );
        } else {
            let mark = self.top;
            let ng = k / 64;
            let count = m.next_multiple_of(8) * ng;
            let a = self.alloc(count * 16);
            let sa = self.alloc(count);
            self.gpu.dispatch(
                "quant",
                [count.div_ceil(64), 1, 1],
                &[x, a, sa, count, m * ng],
            );
            self.gpu.dispatch(
                "int",
                [n / 16, m.div_ceil(16), 1],
                &[a, y, m, n, ng, w, s, sa, b, mode, res, usize::from(packed4)],
            );
            self.top = mark;
        }
    }
    fn windows_at(
        &mut self,
        x: usize,
        rows: usize,
        fi: usize,
        fo: usize,
        c: usize,
        st: usize,
        sf: usize,
        pad: usize,
        l: &Linear,
        y: usize,
    ) {
        let mark = self.top;
        let (n, k, _) = l.lab_shape();
        assert_eq!(k, 9 * c);
        let chunk_rows = (WINDOW_WORDS / (fo * k)).max(1);
        for first in (0..rows).step_by(chunk_rows) {
            let num = (rows - first).min(chunk_rows);
            let len = num * fo * k;
            let a = self.alloc(len);
            let from = x + first * st * fi * c;
            self.flat("windows", len, &[from, a, len, c, fo, fi, st, sf, pad]);
            self.linear_at(l, a, num * fo, 1, 0, y + first * fo * n);
            self.top = mark;
        }
    }
    fn embed(
        &mut self,
        e: &ZapEmbed,
        feats: &[f32],
        t: usize,
        lang: &[f32],
        tc: usize,
        tp: usize,
    ) -> usize {
        let output = self.alloc(tp * 256);
        let mark = self.top;
        // Reserve outputs in reverse lifetime order. A previous level is
        // released only after its last reader has been recorded; Vulkan
        // dependencies order reuse, without host overwrite before submission.
        let t1 = (t - 5) / 2 + 1;
        let c = self.alloc(tc * 19 * 128);
        let keep_c = self.top;
        let b = self.alloc(t1 * 39 * 64);
        let keep_b = self.top;
        let a = self.alloc((t - 2) * 80 * 16);
        let keep_a = self.top;
        let x = self.alloc(t * 80);
        self.gpu.upload(x, &feats[..t * 80]);
        self.windows_at(x, t - 2, 80, 80, 1, 1, 1, 1, &e.c0, a);
        self.top = keep_a;
        self.windows_at(a, t1, 80, 39, 16, 2, 2, 0, &e.c1, b);
        self.top = keep_b;
        self.windows_at(b, tc, 39, 19, 64, 1, 2, 0, &e.c2, c);
        self.top = keep_c;
        let dw = self.constant(&e.dw_w);
        let db = self.constant(&e.dw_b);
        let depth = self.alloc(tc * 2432);
        self.flat("depth", tc * 2432, &[c, depth, tc * 2432, dw, db, tc]);
        let v = self.alloc(tc * 256);
        let keep_v = self.top;
        // Pointwise layers are row-independent; only depthwise needs
        // untouched temporal neighbours. Compute 256 time rows at a time.
        for first in (0..tc).step_by(256) {
            let num = (tc - first).min(256);
            let start = first * 2432;
            let h = self.linear(&e.pw1, depth + start, num * 19, 1, 0);
            let z = self.linear(&e.pw2, h, num * 19, 2, c + start);
            self.linear_at(&e.out, z, num, 0, 0, v + first * 256);
            self.top = keep_v;
        }
        let lv = self.constant(lang);
        self.op(v, output, tp * 256, 0, 256, tc, lv);
        self.top = mark;
        output
    }
    fn rms(&mut self, x: usize, t: usize, d: usize, norm: &RmsNorm) -> usize {
        let y = self.alloc(t * d);
        self.gpu.dispatch(
            "norm",
            [t, 1, 1],
            &[x, y, d, 0, bits(norm.scale), bits(norm.eps2)],
        );
        y
    }
    fn ff(&mut self, z: &ZapFfn, x: usize, t: usize) -> usize {
        let y = self.alloc(t * z.out_proj.n());
        let mark = self.top;
        let h = self.linear(&z.in_proj, x, t, 1, 0);
        self.linear_at(&z.out_proj, h, t, 2, x, y);
        self.top = mark;
        y
    }
    fn attention(&mut self, z: &ZapAttn, orig: usize, x: usize, t: usize, d: usize) -> usize {
        assert_eq!((z.heads, z.qd, z.pd, z.vd), (4, 48, 4, 64));
        let output = self.alloc(t * d);
        let mark = self.top;
        let a = self.rms(orig, t, d, &z.in_norm);
        let q = self.linear(&z.qkp_in_proj, a, t, 0, 0);
        let vg = self.linear(&z.vg_in_proj, x, t, 0, 0);
        let lags = 2 * t - 1;
        let rel = self.alloc(16 * lags);
        let rw = self.constant(&z.rel_w);
        self.gpu.dispatch(
            "rel",
            [lags.div_ceil(16), 4, 1],
            &[
                rw,
                self.basis + (BASIS - t) * BASIS_WORDS_PER_LAG,
                rel,
                lags,
            ],
        );
        let key = self.alloc(t * 192);
        self.gpu
            .dispatch("key", [t.div_ceil(64), 192, 1], &[q, key, t]);
        let score = self.alloc(t * t * 4);
        self.gpu.dispatch(
            "scores",
            [t.div_ceil(16), t.div_ceil(16), 4],
            &[q, key, rel, score, t],
        );
        self.gpu.dispatch("softmax", [t * 4, 1, 1], &[score, t]);
        let wm = self.constant(&z.wm_w);
        let mean = self.alloc(t * 256);
        let v = self.alloc(t * 256);
        self.gpu.dispatch(
            "means",
            [4, t.div_ceil(32), 1],
            &[vg, mean, wm, t, 256, 3, v],
        );
        let y = self.alloc(t * 256);
        self.gpu.dispatch(
            "values",
            [16, t.div_ceil(16), 1],
            &[score, v, mean, vg, y, t],
        );
        self.linear_at(&z.out_proj, y, t, 2, x, output);
        self.top = mark;
        output
    }
    fn conv(&mut self, z: &ZapConv, x: usize, t: usize, d: usize) -> usize {
        assert_eq!(z.kernel, 31);
        let output = self.alloc(t * d);
        let mark = self.top;
        let a = self.alloc(t * d);
        self.op(x, a, t * d, 4, d, 0, 0);
        let xy = self.linear(&z.in_proj, a, t, 0, 0);
        let wm = self.constant(&z.wm_w);
        let dw = self.constant(&z.dw_w);
        let mean = self.alloc(t * d);
        let y = self.alloc(t * d);
        self.gpu.dispatch(
            "means",
            [d / 64, t.div_ceil(32), 1],
            &[xy, mean, wm, t, d, 2, 0],
        );
        self.gpu
            .dispatch("conv", [d / 64, t, 1], &[xy, dw, mean, y, d]);
        self.linear_at(&z.out_proj, y, t, 2, x, output);
        self.top = mark;
        output
    }
    fn stack(&mut self, st: &ZapStack, x: usize, tp: usize) {
        let mark = self.top;
        let t = tp / st.ds;
        let d = st.dim;
        let len = t * d;
        let src = self.linear(&st.proj, x, t, 0, 0);
        let bypass = self.alloc(len);
        self.op(
            src,
            bypass,
            len,
            1,
            d,
            bits(st.residual_scales[0]),
            bits(st.input_scale),
        );
        let stable = self.top;
        for (idx, l) in st.layers.iter().enumerate() {
            let first = self.ff(&l.ff1, src, t);
            let mut z = self.attention(&l.attn, src, first, t, d);
            if let Some(cv) = &l.conv {
                z = self.conv(cv, z, t, d);
                z = self.ff(l.ff2.as_ref().unwrap(), z, t);
            }
            self.op(src, z, len, 3, d, 0, 0);
            let sums = self.alloc(t);
            let scales = self.alloc(t);
            self.gpu.dispatch("norm", [t, 1, 1], &[z, sums, d, 1, 0, 0]);
            let n = &l.norm;
            self.gpu.dispatch(
                "prefix",
                [t.div_ceil(64), 1, 1],
                &[
                    sums,
                    t,
                    bits(n.ballast_sum),
                    bits(n.scale),
                    bits(n.ballast_frames),
                    bits(n.offset),
                    scales,
                ],
            );
            self.op(z, src, len, 5, d, scales, 0);
            self.op(src, bypass, len, 2, d, bits(st.residual_scales[idx + 1]), 0);
            self.top = stable;
        }
        let delta = self.linear(&st.proj_t, bypass, t, 0, 0);
        self.op(delta, x, tp * 256, 2, 256, bits(1.0), 0);
        self.top = mark;
    }
    pub fn encode(
        &mut self,
        z: &ZapEncoder,
        feats: &[f32],
        t: usize,
        lv: &[f32],
    ) -> (Vec<f32>, usize) {
        assert_eq!(
            (z.d0, z.enc_dim, z.ds_max, z.out_ds, z.stacks.len()),
            (256, 512, 4, 2, 4)
        );
        // Do not dispatch against a different model that happens to have
        // four stacks and a 512-channel output. Fixed-width kernels and the
        // scratch bound below depend on the complete pinned layout.
        if self.weights.is_empty() {
            validate_shapes(z);
        }
        assert!(t >= 9 && t <= 2607 && feats.len() >= t * 80 && lv.len() == 256);
        let tc = (t - 7) / 2;
        let tp = tc.next_multiple_of(4);
        let rows = tc.div_ceil(2);
        self.top = 0;
        self.gpu.begin();
        let x = self.embed(&z.embed, feats, t, lv, tc, tp);
        for stack in &z.stacks {
            self.stack(stack, x, tp);
        }
        let result = self.rms(x, rows, 512, &z.out_norm);
        self.gpu.finish();
        let out = self.gpu.download(result, rows * 512);
        assert!(out.iter().all(|v| v.is_finite()));
        (out, rows)
    }
    /// High-water bytes in scratch, bytes of resident tensors (including
    /// position basis), packed-INT4 and INT8 matrix counts, and cumulative
    /// nanoseconds in first-use matrix conversion/upload (not device time).
    pub fn memory_stats(&self) -> (usize, usize, usize, usize, u128) {
        (
            self.high * 4,
            (self.end - SPLIT) * 4,
            self.weights.values().filter(|w| w.packed4).count(),
            self.weights
                .values()
                .filter(|w| w.group != 0 && !w.packed4)
                .count(),
            self.prep_ns,
        )
    }
    pub fn stats(&self) {
        eprintln!(
            "weight sets={} constants={} scratch peak={} KiB resident params={} KiB",
            self.weights.len(),
            self.constants.len(),
            self.high / 256,
            (self.end - SPLIT) / 256
        );
    }
}
