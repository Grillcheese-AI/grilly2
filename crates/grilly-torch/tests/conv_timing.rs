//! Timing of the 3x3 convolutions RIFE spends most of its time in: the
//! residual layers of its five blocks at 1920x1088, flow at full scale,
//! with the epilogue RIFE uses (scale, residual add, leaky_relu). Ignored
//! by default; run with
//! `cargo test --release -p grilly-torch --test conv_timing -- --ignored --nocapture`.

use std::time::Instant;

use grilly_core::{Device, Tensor};
use grilly_torch::conv::{conv2d_fused, Epilogue};

fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

#[test]
#[ignore = "timing, run with --ignored --nocapture"]
fn rife_residual_layers() {
    let dev = Device::default_device().expect("open GPU");
    // (channels, height, width) of each block's residual convolutions
    let layers = [
        (192, 17, 30),
        (128, 34, 60),
        (96, 68, 120),
        (64, 136, 240),
        (32, 272, 480),
    ];
    for (c, h, w) in layers {
        let x = Tensor::from_slice(&dev, &data(c * h * w, 1), &[1, c, h, w]).unwrap();
        let wt = Tensor::from_slice(&dev, &data(c * c * 9, 2), &[c, c, 3, 3]).unwrap();
        let b = Tensor::from_slice(&dev, &data(c, 3), &[c]).unwrap();
        let s = Tensor::from_slice(&dev, &data(c, 4), &[c]).unwrap();
        let epilogue = Epilogue {
            scale: Some(&s),
            residual: Some(&x),
            negative_slope: Some(0.2),
        };
        let run = || conv2d_fused(&x, &wt, Some(&b), &[1], &[1], &[1], 1, epilogue).unwrap();
        for _ in 0..3 {
            run();
        }
        dev.synchronize().unwrap();
        // eight in a row, as a block runs them
        let reps = 10;
        let start = Instant::now();
        for _ in 0..reps {
            for _ in 0..8 {
                run();
            }
            dev.synchronize().unwrap();
        }
        let per = start.elapsed().as_secs_f64() / reps as f64;
        println!("{c:4} channels at {w:3}x{h:3}: {:.3} ms for 8", per * 1e3);
    }
}
