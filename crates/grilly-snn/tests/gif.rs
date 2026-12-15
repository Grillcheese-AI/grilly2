//! The GIF run against the float32 recurrence it encodes.
//!
//! Tolerance: **`==`**, spikes, membrane and threshold. The kernel is the
//! reference's float32 arithmetic in its order, uncontracted, with a
//! correctly rounded division; Rust's f32 is IEEE and never contracts, so
//! there is nothing for a tolerance to absorb.

use grilly_core::{Device, Tensor};
use grilly_snn::gif::{run, GifConfig, STEPS_PER_LAUNCH};

fn dev() -> Device {
    Device::default_device().expect("open GPU")
}

fn data(n: usize, seed: u64, lo: f32, span: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            lo + span * ((s >> 40) as f32 / 16_777_216.0)
        })
        .collect()
}

fn config(alpha: f32, hold: u32) -> GifConfig {
    GifConfig {
        levels: 16,
        decay: (-1.0f64 / 10.0).exp() as f32,
        threshold: 1.0,
        alpha,
        hold,
    }
}

/// numpy's loop (`cubbyllm/selfimprove/gif.py`), in float32.
fn reference(x: &[f32], v: &mut [f32], th: &mut [f32], c: &GifConfig) -> Vec<f32> {
    let n = v.len();
    let l = c.levels as f32;
    let eps = 1e-6f32;
    let mut out = vec![0.0f32; x.len()];
    for (q, row) in x.chunks(n).enumerate() {
        for i in 0..n {
            let (mut vm, mut t, mut count) = (v[i], th[i], 0.0f32);
            for _ in 0..c.hold {
                vm = vm * c.decay + row[i];
                let lim = l * t * 2.0;
                vm = vm.max(-lim).min(lim);
                let s = (vm / (t + eps)).floor().max(0.0).min(l);
                vm -= s * t;
                if c.alpha > 0.0 {
                    t = t + c.alpha * s - c.alpha * (t - c.threshold);
                }
                count += s;
            }
            out[q * n + i] = count;
            v[i] = vm;
            th[i] = t;
        }
    }
    out
}

fn check(pieces: usize, n: usize, c: GifConfig, seed: u64) {
    let dev = dev();
    let x = data(pieces * n, seed, -5.0, 30.0); // reaches L at hold 1
    let v0 = data(n, seed + 1, -1.0, 2.0);
    let th0 = data(n, seed + 2, 0.8, 0.4);
    let (mut v, mut th) = (v0.clone(), th0.clone());
    let want = reference(&x, &mut v, &mut th, &c);
    let gx = Tensor::from_slice(&dev, &x, &[pieces, n]).unwrap();
    let gv = Tensor::from_slice(&dev, &v0, &[n]).unwrap();
    let gt = Tensor::from_slice(&dev, &th0, &[n]).unwrap();
    let (out, v1, t1) = run(&gx, &gv, &gt, c).unwrap();
    let (out, v1, t1) = (
        out.to_vec().unwrap(),
        v1.to_vec().unwrap(),
        t1.to_vec().unwrap(),
    );
    let top = want.iter().cloned().fold(0.0f32, f32::max);
    let diff = out.iter().zip(&want).filter(|(a, b)| a != b).count();
    println!(
        "pieces {pieces} hold {} alpha {}: {diff} counts differ, top count {top}",
        c.hold, c.alpha
    );
    assert_eq!(diff, 0);
    assert!(
        v1.iter().zip(&v).all(|(a, b)| a.to_bits() == b.to_bits()),
        "membrane"
    );
    assert!(
        t1.iter().zip(&th).all(|(a, b)| a.to_bits() == b.to_bits()),
        "threshold"
    );
    assert!(top >= 16.0, "the drive should reach L at least once");
}

#[test]
fn every_step_matches_the_recurrence() {
    check(64, 4096, config(0.01, 1), 1);
    check(64, 4096, config(0.0, 1), 2);
}

#[test]
fn held_pieces_match_and_the_state_carries_across_launches() {
    let pieces = 3 * STEPS_PER_LAUNCH / 8 + 5; // four launches at hold 8
    check(pieces, 1024, config(0.01, 8), 3);
}

#[test]
fn a_state_of_the_wrong_shape_and_hold_zero_are_refused() {
    let dev = dev();
    let x = Tensor::zeros(&dev, &[4, 8]).unwrap();
    let v = Tensor::zeros(&dev, &[7]).unwrap();
    let t = Tensor::zeros(&dev, &[8]).unwrap();
    let e = run(&x, &v, &t, config(0.01, 1)).unwrap_err().to_string();
    assert!(e.contains("without its first dimension"), "{e}");
    let v = Tensor::zeros(&dev, &[8]).unwrap();
    let e = run(&x, &v, &t, config(0.01, 0)).unwrap_err().to_string();
    assert!(e.contains("hold"), "{e}");
}
