// SGNS inner loops over rows padded to a multiple of LANES floats, so no kernel needs a scalar tail.
// aarch64 gets NEON with fused multiply-adds: Rust never contracts `a * b + c` on its own, so the portable
// version compiles to separate fmul and fadd instructions. Other targets use the portable version.

pub const LANES: usize = 16;

// `dots` scores l1 against up to T rows in one pass, so each block of l1 is loaded once per T rows.
// `update` applies a pair's updates in one pass over the columns: each target row moves by g * l1 (the old
// l1), and l1 moves by the sum of g * l2 over the targets (each l2 read before its own update), as in
// word2vec.

#[cfg(target_arch = "aarch64")]
pub use neon::{add_into, axpy_pair, dots, update};
#[cfg(not(target_arch = "aarch64"))]
pub use portable::{add_into, axpy_pair, dots, update};

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub mod portable {
    use super::LANES;

    type Lane = [f32; LANES];

    // Values are moved through local arrays, which LLVM keeps in vector registers without checking
    // whether rows alias.
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Lane {
        unsafe { (p as *const Lane).read_unaligned() }
    }

    #[inline(always)]
    unsafe fn store(p: *mut f32, v: Lane) {
        unsafe { (p as *mut Lane).write_unaligned(v) }
    }

    #[inline(always)]
    pub unsafe fn dots<const T: usize>(
        l1: *const f32,
        rows: &[*mut f32],
        width: usize,
        out: &mut [f32],
    ) {
        let mut acc = [[0f32; LANES]; T];
        for i in (0..width).step_by(LANES) {
            let x = unsafe { load(l1.add(i)) };
            for t in 0..T {
                let y = unsafe { load(rows[t].add(i)) };
                for k in 0..LANES {
                    acc[t][k] += x[k] * y[k];
                }
            }
        }
        for t in 0..T {
            out[t] = acc[t].iter().sum();
        }
    }

    #[inline(always)]
    pub unsafe fn update(l1: *mut f32, steps: &[(*mut f32, f32)], width: usize) {
        for i in (0..width).step_by(LANES) {
            let x = unsafe { load(l1.add(i)) };
            let mut e = [0f32; LANES];
            for &(row, g) in steps {
                let mut y = unsafe { load(row.add(i)) };
                for k in 0..LANES {
                    e[k] += g * y[k];
                    y[k] += g * x[k];
                }
                unsafe { store(row.add(i), y) };
            }
            let mut x = x;
            for k in 0..LANES {
                x[k] += e[k];
            }
            unsafe { store(l1.add(i), x) };
        }
    }

    #[inline(always)]
    pub unsafe fn axpy_pair(x: *const f32, y: *mut f32, e: *mut f32, g: f32, width: usize) {
        for i in (0..width).step_by(LANES) {
            unsafe {
                let (x, mut y_, mut acc) = (load(x.add(i)), load(y.add(i)), load(e.add(i)));
                for k in 0..LANES {
                    acc[k] += g * y_[k];
                    y_[k] += g * x[k];
                }
                store(y.add(i), y_);
                store(e.add(i), acc);
            }
        }
    }

    #[inline(always)]
    pub unsafe fn add_into(dst: *mut f32, src: *const f32, width: usize) {
        for i in (0..width).step_by(LANES) {
            unsafe {
                let (mut d, s) = (load(dst.add(i)), load(src.add(i)));
                for k in 0..LANES {
                    d[k] += s[k];
                }
                store(dst.add(i), d);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub mod neon {
    use super::LANES;
    use std::arch::aarch64::*;

    type Lane = [float32x4_t; 4];

    #[inline(always)]
    unsafe fn load(p: *const f32) -> Lane {
        unsafe {
            [
                vld1q_f32(p),
                vld1q_f32(p.add(4)),
                vld1q_f32(p.add(8)),
                vld1q_f32(p.add(12)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn store(p: *mut f32, v: Lane) {
        unsafe {
            vst1q_f32(p, v[0]);
            vst1q_f32(p.add(4), v[1]);
            vst1q_f32(p.add(8), v[2]);
            vst1q_f32(p.add(12), v[3]);
        }
    }

    #[inline(always)]
    pub unsafe fn dots<const T: usize>(
        l1: *const f32,
        rows: &[*mut f32],
        width: usize,
        out: &mut [f32],
    ) {
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); 4]; T];
            for i in (0..width).step_by(LANES) {
                let x = load(l1.add(i));
                for t in 0..T {
                    let y = load(rows[t].add(i));
                    for k in 0..4 {
                        acc[t][k] = vfmaq_f32(acc[t][k], x[k], y[k]);
                    }
                }
            }
            for t in 0..T {
                let a = acc[t];
                out[t] = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
            }
        }
    }

    #[inline(always)]
    pub unsafe fn update(l1: *mut f32, steps: &[(*mut f32, f32)], width: usize) {
        unsafe {
            for i in (0..width).step_by(LANES) {
                let x = load(l1.add(i));
                let mut e = [vdupq_n_f32(0.0); 4];
                for &(row, g) in steps {
                    let mut y = load(row.add(i));
                    for k in 0..4 {
                        e[k] = vfmaq_n_f32(e[k], y[k], g);
                        y[k] = vfmaq_n_f32(y[k], x[k], g);
                    }
                    store(row.add(i), y);
                }
                let mut x = x;
                for k in 0..4 {
                    x[k] = vaddq_f32(x[k], e[k]);
                }
                store(l1.add(i), x);
            }
        }
    }

    #[inline(always)]
    pub unsafe fn axpy_pair(x: *const f32, y: *mut f32, e: *mut f32, g: f32, width: usize) {
        unsafe {
            for i in (0..width).step_by(LANES) {
                let (x_, mut y_, mut acc) = (load(x.add(i)), load(y.add(i)), load(e.add(i)));
                for k in 0..4 {
                    acc[k] = vfmaq_n_f32(acc[k], y_[k], g);
                    y_[k] = vfmaq_n_f32(y_[k], x_[k], g);
                }
                store(y.add(i), y_);
                store(e.add(i), acc);
            }
        }
    }

    #[inline(always)]
    pub unsafe fn add_into(dst: *mut f32, src: *const f32, width: usize) {
        unsafe {
            for i in (0..width).step_by(LANES) {
                let (mut d, s) = (load(dst.add(i)), load(src.add(i)));
                for k in 0..4 {
                    d[k] = vaddq_f32(d[k], s[k]);
                }
                store(dst.add(i), d);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::rng::Rng;

    fn random(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.next_f32() - 0.5).collect()
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    macro_rules! matches_scalar {
        ($name:ident, $m:path) => {
            #[test]
            fn $name() {
                use $m as kern;
                let (width, k) = (48, 6);
                let mut rng = Rng::from_words(&[5, 6, 7, 8]);
                let mut l1 = random(&mut rng, width);
                let mut syn1 = random(&mut rng, width * k);
                let gs = random(&mut rng, k);
                let (mut l1_ref, mut syn1_ref) = (l1.clone(), syn1.clone());
                let rows: Vec<*mut f32> = (0..k)
                    .map(|t| unsafe { syn1.as_mut_ptr().add(t * width) })
                    .collect();

                let mut got = [0f32; 6];
                unsafe {
                    kern::dots::<4>(l1.as_ptr(), &rows[..4], width, &mut got[..4]);
                    kern::dots::<2>(l1.as_ptr(), &rows[4..], width, &mut got[4..]);
                }
                for t in 0..k {
                    let want: f32 = (0..width).map(|i| l1[i] * syn1[t * width + i]).sum();
                    assert!(
                        (got[t] - want).abs() < 1e-5,
                        "dot {t}: {} vs {want}",
                        got[t]
                    );
                }

                let steps: Vec<(*mut f32, f32)> =
                    rows.iter().copied().zip(gs.iter().copied()).collect();
                unsafe { kern::update(l1.as_mut_ptr(), &steps, width) };
                let mut e = vec![0f32; width];
                for t in 0..k {
                    for i in 0..width {
                        e[i] += gs[t] * syn1_ref[t * width + i];
                        syn1_ref[t * width + i] += gs[t] * l1_ref[i];
                    }
                }
                for i in 0..width {
                    l1_ref[i] += e[i];
                }
                assert!(close(&l1, &l1_ref), "update l1");
                assert!(close(&syn1, &syn1_ref), "update syn1");

                let mut acc = vec![0f32; width];
                let (x, mut y) = (l1.clone(), syn1[..width].to_vec());
                let y_ref: Vec<f32> = (0..width).map(|i| y[i] + gs[0] * x[i]).collect();
                let acc_ref: Vec<f32> = (0..width).map(|i| gs[0] * y[i]).collect();
                unsafe {
                    kern::axpy_pair(x.as_ptr(), y.as_mut_ptr(), acc.as_mut_ptr(), gs[0], width)
                };
                assert!(close(&y, &y_ref), "axpy_pair y");
                assert!(close(&acc, &acc_ref), "axpy_pair e");

                let mut d = x.clone();
                unsafe { kern::add_into(d.as_mut_ptr(), acc.as_ptr(), width) };
                let d_ref: Vec<f32> = (0..width).map(|i| x[i] + acc[i]).collect();
                assert!(close(&d, &d_ref), "add_into");
            }
        };
    }

    matches_scalar!(portable_matches_scalar, super::portable);
    #[cfg(target_arch = "aarch64")]
    matches_scalar!(neon_matches_scalar, super::neon);
}
