//! H.264 decoding on the card's video decode queue, against ffmpeg.
//!
//! Each clip is made with the `ffmpeg` on PATH (libx264) and decoded twice:
//! by the card (`decode::H264Decoder`) and by ffmpeg to raw 4:2:0. H.264
//! decoding is exact integer arithmetic, so every frame's luma and chroma
//! samples must be equal, byte for byte, in the same display order. The
//! test is skipped, with a line saying so, without ffmpeg or without a
//! device that decodes H.264.

use grilly_core::Device;
use grilly_video::decode::{H264Decoder, Options};
use std::path::{Path, PathBuf};
use std::process::Command;

fn tool(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn make(name: &str, size: &str, frames: u32, args: &[&str]) -> Option<PathBuf> {
    if !tool("ffmpeg") {
        eprintln!("skipped: ffmpeg not on PATH");
        return None;
    }
    let dir = std::env::temp_dir().join("grilly-h264-tests");
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join(format!("dec_{name}.mp4"));
    let src = format!("testsrc2=size={size}:rate=30,noise=alls=12:allf=t");
    let st = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            &src,
            "-frames:v",
            &frames.to_string(),
        ])
        .args(["-pix_fmt", "yuv420p", "-c:v", "libx264"])
        .args(args)
        .arg(&out)
        .status()
        .expect("ffmpeg runs");
    assert!(st.success(), "ffmpeg failed for {name}");
    Some(out)
}

fn device() -> Option<Device> {
    let d = Device::open().ok()?;
    if d.h264_decode_supported() {
        Some(d)
    } else {
        eprintln!("skipped: this device has no H.264 video decode queue");
        None
    }
}

/// ffmpeg's frames as planar 4:2:0, in display order.
fn reference(path: &Path, w: usize, h: usize) -> Vec<Vec<u8>> {
    let o = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
        .output()
        .expect("ffmpeg runs");
    assert!(o.status.success());
    let n = w * h * 3 / 2;
    assert_eq!(o.stdout.len() % n, 0);
    o.stdout.chunks(n).map(<[u8]>::to_vec).collect()
}

/// Decode `path` on the card and compare every frame with ffmpeg's.
fn same_as_ffmpeg(dev: &Device, path: &Path) -> usize {
    let mut dec =
        H264Decoder::open(dev, path, Options::default()).expect("the card takes the stream");
    let (w, h) = dec.size();
    let (w, h) = (w as usize, h as usize);
    let want = reference(path, w, h);
    let mut got = 0;
    while let Some(p) = dec.next_planes().expect("a frame decodes") {
        let i = p.index as usize;
        assert!(i < want.len(), "more frames than ffmpeg's {}", want.len());
        let y = &p.luma.to_bytes().unwrap()[..w * h];
        let uv = &p.chroma.to_bytes().unwrap()[..w * h / 2];
        let r = &want[i];
        let luma_off = y.iter().zip(&r[..w * h]).filter(|(a, b)| a != b).count();
        let (ru, rv) = r[w * h..].split_at(w * h / 4);
        let chroma_off = (0..w * h / 4)
            .filter(|&k| uv[2 * k] != ru[k] || uv[2 * k + 1] != rv[k])
            .count();
        assert_eq!(
            (luma_off, chroma_off),
            (0, 0),
            "{}: frame {i} differs (luma, chroma samples)",
            path.display()
        );
        got += 1;
    }
    assert_eq!(got, want.len(), "{}: frame count", path.display());
    got
}

#[test]
fn baseline_cavlc() {
    let (Some(dev), Some(clip)) = (
        device(),
        make("baseline", "320x240", 40, &["-profile:v", "baseline"]),
    ) else {
        return;
    };
    assert_eq!(same_as_ffmpeg(&dev, &clip), 40);
}

#[test]
fn main_with_b_frames_and_cropping() {
    let Some(dev) = device() else { return };
    let Some(clip) = make("main", "640x360", 40, &["-profile:v", "main", "-bf", "2"]) else {
        return;
    };
    assert_eq!(same_as_ffmpeg(&dev, &clip), 40);
}

#[test]
fn high_with_b_pyramid() {
    let Some(dev) = device() else { return };
    let args = [
        "-profile:v",
        "high",
        "-bf",
        "3",
        "-x264-params",
        "b-pyramid=normal:ref=4",
    ];
    let Some(clip) = make("high", "352x288", 48, &args) else {
        return;
    };
    assert_eq!(same_as_ffmpeg(&dev, &clip), 48);
}

#[test]
fn high_with_scaling_matrices() {
    let Some(dev) = device() else { return };
    let Some(clip) = make(
        "cqm",
        "320x240",
        24,
        &["-profile:v", "high", "-x264-params", "cqm=jvt"],
    ) else {
        return;
    };
    assert_eq!(same_as_ffmpeg(&dev, &clip), 24);
}

#[test]
fn frequent_idrs_at_1080_lines() {
    let Some(dev) = device() else { return };
    let Some(clip) = make("idr1080", "1920x1080", 20, &["-g", "5", "-bf", "1"]) else {
        return;
    };
    assert_eq!(same_as_ffmpeg(&dev, &clip), 20);
}
