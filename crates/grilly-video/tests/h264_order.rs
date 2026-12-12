//! The MP4 reader and the H.264 parser, on the host (no GPU).
//!
//! Clips are made here with the `ffmpeg` on PATH (libx264), each covering a
//! part of the parser: Baseline (POC type 2, CAVLC), Main with B frames
//! (POC type 0, CABAC), High with B-pyramid (MMCO 1, 8x8 transform),
//! scaling matrices (x264 puts them in the PPS), and frequent IDRs. A test is skipped, with
//! a line saying so, when ffmpeg or ffprobe is missing.
//!
//! The reference is ffprobe: the frame count, and each frame's picture
//! type in display order. The parser passes when its display order (the
//! decoded picture buffer's bumping by picture order count) gives exactly
//! ffprobe's sequence, and the frames' MP4 presentation times only ever
//! increase. Exact equality: picture order is integer arithmetic.
//!
//! `GRILLY_VIDEO_CLIPS` (paths separated by `;`) adds files on this
//! machine to the same check.

use grilly_video::{h264, mp4};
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
    if !tool("ffmpeg") || !tool("ffprobe") {
        eprintln!("skipped: ffmpeg / ffprobe not on PATH");
        return None;
    }
    let dir = std::env::temp_dir().join("grilly-h264-tests");
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join(format!("{name}.mp4"));
    let src = format!("testsrc2=size={size}:rate=30,noise=alls=12:allf=t");
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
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
    .arg(&out);
    let st = cmd.status().expect("ffmpeg runs");
    assert!(st.success(), "ffmpeg failed for {name}");
    Some(out)
}

/// ffprobe's picture types in display order.
fn probe(path: &Path) -> Vec<char> {
    let o = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pict_type",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("ffprobe runs");
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| l.trim().chars().next())
        .collect()
}

/// The parser's display order: (picture type, presentation time) per frame.
fn order(path: &Path) -> (Vec<char>, Vec<i64>, u64) {
    let (mut f, track) = mp4::open(path).expect("mp4 opens");
    let mut seq = h264::Sequencer::new(&track.avcc, 17).expect("a supported stream");
    let mut kinds = Vec::new();
    let mut shown = Vec::new();
    for (i, s) in track.samples.iter().enumerate() {
        let data = mp4::read(&mut f, s).unwrap();
        let mut kind = '?';
        let out = seq
            .step(&data, i as u64, |step| {
                kind = if step.access.intra {
                    'I'
                } else if step.access.header.kind == h264::slice::SliceKind::B {
                    'B'
                } else {
                    'P'
                };
                assert!(step.picture.refs.len() <= usize::from(step.sps.max_num_ref_frames));
                Ok(())
            })
            .expect("a step");
        kinds.push(kind);
        shown.extend(out);
    }
    shown.extend(seq.flush());
    let types = shown.iter().map(|&i| kinds[i as usize]).collect();
    let pts = shown
        .iter()
        .map(|&i| track.samples[i as usize].pts)
        .collect();
    (types, pts, seq.gap_frames())
}

fn check(path: &Path) {
    let want = probe(path);
    let (got, pts, gaps) = order(path);
    assert_eq!(got.len(), want.len(), "{}: frame count", path.display());
    assert_eq!(
        got,
        want,
        "{}: picture types in display order",
        path.display()
    );
    assert!(
        pts.windows(2).all(|w| w[0] < w[1]),
        "{}: presentation times out of order",
        path.display()
    );
    assert_eq!(
        gaps,
        0,
        "{}: frames inferred from frame_num gaps",
        path.display()
    );
    eprintln!(
        "{}: {} frames in ffprobe's display order",
        path.display(),
        got.len()
    );
}

#[test]
fn baseline_poc_type_2_cavlc() {
    if let Some(p) = make(
        "baseline",
        "320x240",
        90,
        &["-profile:v", "baseline", "-g", "30"],
    ) {
        let (_, t) = mp4::open(&p).unwrap();
        let mut parser = h264::Parser::new(&t.avcc).unwrap();
        let sps = parser.params.sps.values().next().unwrap().clone();
        assert_eq!((sps.profile_idc, sps.poc_type), (66, 2));
        assert_eq!(sps.coded_size(), (320, 240));
        let (mut f, t) = mp4::open(&p).unwrap();
        let first = parser
            .access(&mp4::read(&mut f, &t.samples[0]).unwrap())
            .unwrap()
            .unwrap();
        assert!(first.header.idr && first.intra);
        check(&p);
    }
}

#[test]
fn main_with_b_frames_poc_type_0() {
    if let Some(p) = make(
        "main_b",
        "640x360",
        120,
        &["-profile:v", "main", "-bf", "3", "-g", "60"],
    ) {
        let (_, t) = mp4::open(&p).unwrap();
        let sps = h264::Parser::new(&t.avcc)
            .unwrap()
            .params
            .sps
            .values()
            .next()
            .unwrap()
            .clone();
        assert_eq!((sps.profile_idc, sps.poc_type), (77, 0));
        // 360 lines are coded as 368 and cropped
        assert_eq!(sps.coded_size(), (640, 368));
        assert_eq!(sps.display_rect(), (0, 0, 640, 360));
        check(&p);
    }
}

#[test]
fn high_with_b_pyramid_and_mmco() {
    let args = [
        "-profile:v",
        "high",
        "-bf",
        "4",
        "-x264-params",
        "b-pyramid=normal:ref=4",
        "-g",
        "48",
    ];
    if let Some(p) = make("high_pyramid", "480x272", 150, &args) {
        check(&p);
    }
}

#[test]
fn high_with_scaling_matrices() {
    let args = ["-profile:v", "high", "-bf", "2", "-x264-params", "cqm=jvt"];
    if let Some(p) = make("high_cqm", "352x288", 60, &args) {
        let (_, t) = mp4::open(&p).unwrap();
        // x264 signals JVT's matrices in the PPS by the flag alone: every
        // list absent, so each falls back to its default (Table 7-2, rule A)
        let pps = h264::Parser::new(&t.avcc)
            .unwrap()
            .params
            .pps
            .values()
            .next()
            .unwrap()
            .clone();
        let s = pps
            .scaling
            .expect("cqm=jvt sets pic_scaling_matrix_present_flag");
        assert!(pps.transform_8x8_mode);
        assert_eq!((s.present, s.use_default), (0, 0));
        check(&p);
    }
}

#[test]
fn frequent_idrs_and_1080_lines() {
    let args = [
        "-profile:v",
        "high",
        "-bf",
        "2",
        "-g",
        "10",
        "-keyint_min",
        "10",
    ];
    if let Some(p) = make("idr_1080", "1920x1080", 40, &args) {
        let (_, t) = mp4::open(&p).unwrap();
        let sps = h264::Parser::new(&t.avcc)
            .unwrap()
            .params
            .sps
            .values()
            .next()
            .unwrap()
            .clone();
        assert_eq!(sps.coded_size(), (1920, 1088));
        assert_eq!(sps.display_rect(), (0, 0, 1920, 1080));
        check(&p);
    }
}

#[test]
fn other_codecs_and_containers_are_refused_by_name() {
    if !tool("ffmpeg") {
        eprintln!("skipped: ffmpeg not on PATH");
        return;
    }
    let dir = std::env::temp_dir().join("grilly-h264-tests");
    std::fs::create_dir_all(&dir).unwrap();
    let cases: [(&str, &[&str], &str); 3] = [
        ("mpeg4.mp4", &["-c:v", "mpeg4"], "MPEG-4 Part 2"),
        (
            "frag.mp4",
            &["-c:v", "libx264", "-movflags", "frag_keyframe+empty_moov"],
            "fragmented",
        ),
        ("clip.mkv", &["-c:v", "libx264"], "Matroska"),
    ];
    for (name, args, why) in cases {
        let out = dir.join(name);
        let st = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x120:rate=10",
                "-frames:v",
                "10",
            ])
            .args(args)
            .arg(&out)
            .status()
            .unwrap();
        assert!(st.success());
        let err = mp4::open(&out)
            .err()
            .unwrap_or_else(|| panic!("{name} was not refused"));
        assert!(err.to_string().contains(why), "{name}: {err}");
    }
}

#[test]
fn clips_on_this_machine() {
    let Ok(list) = std::env::var("GRILLY_VIDEO_CLIPS") else {
        eprintln!("skipped: GRILLY_VIDEO_CLIPS not set");
        return;
    };
    for p in list.split(';').filter(|s| !s.is_empty()) {
        match mp4::open(Path::new(p))
            .and_then(|(_, t)| h264::Sequencer::new(&t.avcc, 17).map(|_| ()))
        {
            Ok(()) => check(Path::new(p)),
            Err(e) => eprintln!("{p}: refused: {e}"),
        }
    }
}
