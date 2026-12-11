//! When to generate, and when to show what was generated.
//!
//! A captured window delivers a frame whenever its content changes, with
//! the time it was composed. Nothing says what the content's own frame
//! rate is, so it is estimated: [`Pacer`] smooths the intervals between
//! arrivals and decides, frame by frame, whether to generate between the
//! last two. [`Schedule`] then spaces the outputs evenly, one behind the
//! other, however long each took to compute, with no more delay than the
//! unevenness of the arrivals needs.
//!
//! All times are seconds on one monotonic clock. Nothing here touches the
//! system, so it is tested with plain numbers.

use std::collections::VecDeque;

/// A gap this long is a pause, a seek or a stall, not a frame interval.
const MAX_INTERVAL: f64 = 0.25;
/// Arrivals the frame time is averaged over: about half a second of video.
const WINDOW: usize = 16;
/// A gap this many times the usual one is a break, not skipped frames. Up
/// to here, generating across the gap fills it.
const BREAK: f64 = 3.5;
/// Output may exceed the display's rate by this factor before generating
/// is pointless (rates are never exact: 59.94 on 60, 23.976 on 24).
const HEADROOM: f64 = 1.15;

/// What to do with a frame that has just arrived.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// Nothing to pair it with (the first frame, or the first after a
    /// break): show it as it is.
    Hold,
    /// Generate between the previous frame and this one. `interval` is
    /// the source's frame time.
    Generate { interval: f64 },
    /// The source already changes as fast as the display can show
    /// `factor` times over: show it as it is.
    Fast,
}

/// Estimates the source's frame time from arrival times.
///
/// The estimate is the mean gap over the last [`WINDOW`] arrivals, not a
/// typical gap. Frames reach a display on its refresh ticks, so the gaps
/// between them are whole numbers of ticks and rarely equal: 30 fps on a
/// 60 Hz display is 2, 2, 2, ...; 24 fps on 60 Hz is 2, 3, 2, 3; and one
/// player's 30 fps on a 75 Hz display was measured at 2, 2, 2, 4. Only the
/// mean is the content's frame time. An estimator that discards the long
/// gaps as outliers settles on the short one, a rate the source never had.
#[derive(Debug)]
pub struct Pacer {
    refresh_hz: f64,
    factor: usize,
    /// Recent arrival times, oldest first.
    times: VecDeque<f64>,
}

impl Pacer {
    /// `refresh_hz` is the display's rate; `factor` the rate multiple wanted.
    pub fn new(refresh_hz: f64, factor: usize) -> Pacer {
        Pacer {
            refresh_hz,
            factor: factor.max(1),
            times: VecDeque::with_capacity(WINDOW + 1),
        }
    }

    /// The source's frame time, once two frames have arrived.
    pub fn interval(&self) -> Option<f64> {
        let (first, last) = (self.times.front()?, self.times.back()?);
        (self.times.len() > 1).then(|| (last - first) / (self.times.len() - 1) as f64)
    }

    /// Forget the source: the next frame is a first frame.
    pub fn reset(&mut self) {
        self.times.clear();
    }

    fn restart(&mut self, t: f64) -> Step {
        self.times.clear();
        self.times.push_back(t);
        Step::Hold
    }

    /// A frame composed at time `t` has arrived.
    pub fn on_frame(&mut self, t: f64) -> Step {
        let Some(&last) = self.times.back() else {
            return self.restart(t);
        };
        let dt = t - last;
        if dt <= 0.0 || dt > MAX_INTERVAL {
            return self.restart(t);
        }
        // with a few frames seen, a gap far beyond the usual one is a break too
        if self.times.len() >= 4 && self.interval().is_some_and(|usual| dt > usual * BREAK) {
            return self.restart(t);
        }
        self.times.push_back(t);
        if self.times.len() > WINDOW + 1 {
            self.times.pop_front();
        }
        let interval = self.interval().expect("two arrivals");
        if self.factor as f64 / interval > self.refresh_hz * HEADROOM {
            Step::Fast
        } else {
            Step::Generate { interval }
        }
    }
}

/// Pairs looked back over for slack: about half a second, longer than the
/// cycle of the usual cadences (2, 2, 2, 4 ticks is four pairs).
const SLACK_WINDOW: usize = 16;
/// While the schedule has slack, an output may come this share of the
/// spacing early: slack drains within a fraction of a second, and no two
/// outputs come visibly closer together than the rest.
const CATCH_UP: f64 = 0.1;

/// Spaces output frames evenly, as early as the arrivals allow.
///
/// The outputs of one source pair (the generated frames, then the newer
/// source frame) are due `interval / factor` apart. The first is due as
/// soon as it is ready, but never less than one spacing after the last
/// frame already scheduled, so a pair that computed quickly does not
/// crowd the one before it.
///
/// Even spacing needs some lead: after frames arrive close together, the
/// next pair is ready before its turn and waits for it. But lead the
/// arrivals never use is only latency, and once it is there nothing above
/// removes it: on a 30 fps player it was measured at 46 ms beyond what was
/// needed, and growing with a faster generator. So the schedule also keeps
/// the least lead any recent pair had. If that is above zero, no pair in
/// the last half second needed it, and outputs come up to [`CATCH_UP`] of
/// a spacing early until it is gone.
#[derive(Debug, Default)]
pub struct Schedule {
    last_due: Option<f64>,
    /// How long before its turn each recent pair was ready, less what the
    /// schedule has caught up since.
    leads: VecDeque<f64>,
}

impl Schedule {
    pub fn new() -> Schedule {
        Schedule::default()
    }

    /// Forget what was scheduled (after a break).
    pub fn reset(&mut self) {
        self.last_due = None;
        self.leads.clear();
    }

    /// Due times for `count` frames that became ready at `ready`, spaced
    /// `spacing` apart.
    pub fn place(&mut self, ready: f64, spacing: f64, count: usize) -> Vec<f64> {
        let mut due = match self.last_due {
            // more than a few spacings late: the old rhythm is gone, restart it
            Some(last) if ready - last <= 4.0 * spacing => {
                let turn = last + spacing;
                self.leads.push_back((turn - ready).max(0.0));
                if self.leads.len() > SLACK_WINDOW {
                    self.leads.pop_front();
                }
                // what no recent pair needed; every lead shrinks by what is caught up
                let slack = self.leads.iter().copied().fold(f64::INFINITY, f64::min);
                let early = slack.min(CATCH_UP * spacing);
                self.leads.iter_mut().for_each(|lead| *lead -= early);
                (turn - early).max(ready)
            }
            _ => {
                self.leads.clear();
                self.leads.push_back(0.0);
                ready
            }
        };
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(due);
            self.last_due = Some(due);
            due += spacing;
        }
        out
    }

    /// A single frame shown as soon as it is ready (a held or fast frame).
    pub fn now(&mut self, ready: f64) -> f64 {
        let due = self.last_due.map_or(ready, |last| ready.max(last));
        self.last_due = Some(due);
        due
    }
}

/// The share of the source's frame time that generating may take. The
/// rest is for capture, presenting, and the jitter in both.
const LOAD_LIMIT: f64 = 0.85;
/// Frames looked back over, about a second of video, and how many of them
/// may be over the limit before the generator is called too slow. A count,
/// not an average: the first frames of a run are several times too slow
/// (kernels compile, weights upload), and an average takes seconds to
/// forget them.
const LOAD_WINDOW: u32 = 30;
const LOAD_TOO_MANY: u32 = 20;
/// Frames at the start that are not counted at all.
const LOAD_WARMUP: u32 = 15;
const LOAD_SMOOTHING: f64 = 0.1;

/// Notices when generating cannot keep up with the source.
///
/// Work that takes longer than the source's frame time is never finished
/// before the next frame arrives. Frames get skipped, the generator has to
/// bridge larger and larger jumps, and what is shown arrives late: worse
/// than not generating at all, with the GPU busy the whole time. `Load`
/// counts the recent frames whose work ran over, and says when most did.
#[derive(Debug, Default)]
pub struct Load {
    /// One bit per recent frame, the newest lowest: set if it ran over.
    history: u32,
    samples: u32,
    ratio: f64,
}

impl Load {
    pub fn new() -> Load {
        Load::default()
    }

    /// Start measuring afresh (the window changed size).
    pub fn reset(&mut self) {
        *self = Load::default();
    }

    /// The smoothed share of the frame time the work takes, for reporting.
    pub fn ratio(&self) -> f64 {
        self.ratio
    }

    /// One captured frame took `work` seconds against a source frame time
    /// of `interval`. Returns true once the generator is too slow.
    pub fn record(&mut self, work: f64, interval: f64) -> bool {
        if interval <= 0.0 {
            return false;
        }
        let ratio = work / interval;
        self.ratio = if self.samples == 0 {
            ratio
        } else {
            self.ratio + LOAD_SMOOTHING * (ratio - self.ratio)
        };
        self.samples += 1;
        if self.samples <= LOAD_WARMUP {
            return false;
        }
        let over = u32::from(ratio > LOAD_LIMIT);
        self.history = (self.history << 1 | over) & ((1 << LOAD_WINDOW) - 1);
        self.samples >= LOAD_WARMUP + LOAD_WINDOW && self.history.count_ones() >= LOAD_TOO_MANY
    }
}

/// A frame at least this black (as a share of its pixels) counts as blank.
const BLANK_SHARE: f64 = 0.8;
/// Blank frames in a row before generating stops, and frames with a
/// picture in a row before it starts again.
const BLANK_ENTER: u32 = 3;
const BLANK_LEAVE: u32 = 3;

/// Notices when the captured frames are blank.
///
/// Protected video (most paid streaming) comes back black from screen
/// capture, by design. Shown in the overlay, those frames would cover the
/// real video with black. A black scene in ordinary video looks the same
/// and has nothing to generate either. So while most of each frame is
/// black, the program steps aside: nothing is generated and the overlay
/// hides, and the window is seen as it is.
#[derive(Debug, Default)]
pub struct Blank {
    black_run: u32,
    clear_run: u32,
    blank: bool,
}

impl Blank {
    pub fn new() -> Blank {
        Blank::default()
    }

    pub fn is_blank(&self) -> bool {
        self.blank
    }

    /// A frame of which `share` is black has arrived. Returns whether the
    /// frames are blank now.
    pub fn record(&mut self, share: f64) -> bool {
        if share >= BLANK_SHARE {
            self.black_run += 1;
            self.clear_run = 0;
            if self.black_run >= BLANK_ENTER {
                self.blank = true;
            }
        } else {
            self.clear_run += 1;
            self.black_run = 0;
            if self.clear_run >= BLANK_LEAVE {
                self.blank = false;
            }
        }
        self.blank
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(p: &mut Pacer, times: impl IntoIterator<Item = f64>) -> Vec<Step> {
        times.into_iter().map(|t| p.on_frame(t)).collect()
    }

    /// Arrival times for gaps that repeat `pattern`, in refresh ticks.
    fn ticks(pattern: &[u32], refresh: f64, frames: usize) -> Vec<f64> {
        let mut t = 0.0;
        let mut times = vec![t];
        for i in 0..frames {
            t += pattern[i % pattern.len()] as f64 / refresh;
            times.push(t);
        }
        times
    }

    #[test]
    fn thirty_on_sixty_generates_at_the_source_interval() {
        let mut p = Pacer::new(60.0, 2);
        let steps = feed(&mut p, (0..20).map(|i| i as f64 / 30.0));
        assert_eq!(steps[0], Step::Hold);
        for s in &steps[1..] {
            match s {
                Step::Generate { interval } => assert!((interval - 1.0 / 30.0).abs() < 1e-9),
                other => panic!("expected Generate, got {other:?}"),
            }
        }
    }

    #[test]
    fn uneven_arrivals_give_the_mean_not_the_commonest_gap() {
        // (gaps in refresh ticks, refresh rate, the content's frame rate)
        for (pattern, refresh, fps) in [
            (&[2, 3][..], 60.0, 24.0),       // 24 fps film on 60 Hz
            (&[2, 3][..], 75.0, 30.0),       // 30 fps on 75 Hz, alternating
            (&[2, 2, 2, 4][..], 75.0, 30.0), // 30 fps on 75 Hz as ffplay was measured to show it
            (&[3, 2, 2, 3, 2][..], 60.0, 25.0),
        ] {
            let mut p = Pacer::new(refresh, 2);
            let steps = feed(&mut p, ticks(pattern, refresh, 60));
            assert!(
                steps[1..]
                    .iter()
                    .all(|s| matches!(s, Step::Generate { .. })),
                "{pattern:?}: {steps:?}"
            );
            let interval = p.interval().unwrap();
            assert!(
                (interval - 1.0 / fps).abs() < 0.04 / fps,
                "{pattern:?} at {refresh} Hz: {:.2} fps, expected {fps}",
                1.0 / interval
            );
        }
    }

    #[test]
    fn the_estimate_is_good_within_a_few_frames() {
        let mut p = Pacer::new(75.0, 2);
        feed(&mut p, ticks(&[2, 2, 2, 4], 75.0, 8));
        let interval = p.interval().unwrap();
        assert!((interval - 1.0 / 30.0).abs() < 0.002, "{interval}");
    }

    #[test]
    fn a_source_as_fast_as_the_display_is_left_alone() {
        let mut p = Pacer::new(60.0, 2);
        let steps = feed(&mut p, (0..10).map(|i| i as f64 / 60.0));
        assert!(steps[1..].iter().all(|s| *s == Step::Fast));
        // the same source on a 144 Hz display has room for twice the frames
        let mut p = Pacer::new(144.0, 2);
        let steps = feed(&mut p, (0..10).map(|i| i as f64 / 60.0));
        assert!(steps[1..]
            .iter()
            .all(|s| matches!(s, Step::Generate { .. })));
    }

    #[test]
    fn a_pause_is_not_interpolated_across() {
        let mut p = Pacer::new(60.0, 2);
        feed(&mut p, (0..5).map(|i| i as f64 / 30.0));
        assert_eq!(p.on_frame(2.0), Step::Hold); // paused for almost two seconds
        assert!(matches!(
            p.on_frame(2.0 + 1.0 / 30.0),
            Step::Generate { .. }
        ));
        // a stall of a few frames, short in seconds but far beyond the usual gap
        let mut p = Pacer::new(60.0, 2);
        feed(&mut p, (0..10).map(|i| i as f64 / 60.0));
        assert_eq!(p.on_frame(9.0 / 60.0 + 0.1), Step::Hold);
    }

    #[test]
    fn skipped_frames_are_filled_and_barely_move_the_estimate() {
        let mut p = Pacer::new(60.0, 2);
        feed(&mut p, (0..12).map(|i| i as f64 / 30.0));
        // frame 12 never arrived
        match p.on_frame(13.0 / 30.0) {
            Step::Generate { interval } => {
                assert!((interval * 30.0 - 1.0).abs() < 0.1, "{interval}")
            }
            other => panic!("expected Generate, got {other:?}"),
        }
    }

    #[test]
    fn a_new_frame_rate_is_learned_within_the_window() {
        let mut p = Pacer::new(144.0, 2);
        feed(&mut p, (0..10).map(|i| i as f64 / 24.0));
        let start = 9.0 / 24.0;
        let steps = feed(&mut p, (1..=20).map(|i| start + i as f64 / 60.0));
        assert!((p.interval().unwrap() - 1.0 / 60.0).abs() < 1e-9);
        assert!(matches!(steps.last(), Some(Step::Generate { .. })));
    }

    #[test]
    fn work_longer_than_the_frame_time_is_noticed_within_a_second_or_so() {
        let interval = 1.0 / 30.0;
        // comfortably inside the frame time: never
        let mut load = Load::new();
        assert!((0..300).all(|_| !load.record(0.022, interval)));
        assert!((load.ratio() - 0.66).abs() < 0.01);
        // just over it, the case that falls behind slowly: at the first verdict
        let mut load = Load::new();
        assert_eq!((0..60).position(|_| load.record(0.034, interval)), Some(44));
        // a slow start is not held against a generator that then keeps up,
        // however slow the start was
        let mut load = Load::new();
        let work = |i: usize| if i < 30 { 0.4 } else { 0.022 };
        assert!((0..300).all(|i| !load.record(work(i), interval)));
        // nor is the odd slow frame
        let mut load = Load::new();
        let work = |i: usize| if i.is_multiple_of(4) { 0.05 } else { 0.02 };
        assert!((0..300).all(|i| !load.record(work(i), interval)));
        // and a new window size is a new measurement
        let mut load = Load::new();
        while !load.record(0.05, interval) {}
        load.reset();
        assert!(!load.record(0.05, interval));
    }

    #[test]
    fn blank_frames_stop_generating_after_a_few_and_a_picture_restarts_it() {
        let mut blank = Blank::new();
        // letterboxed video (bars a quarter of the frame) and a dark scene
        // are not blank
        assert!((0..50).all(|_| !blank.record(0.25)));
        assert!(!blank.record(0.79));
        // protected video, about nine tenths of the window black
        let states: Vec<bool> = (0..5).map(|_| blank.record(0.9)).collect();
        assert_eq!(states, [false, false, true, true, true]);
        // one frame with a picture does not bring the overlay back
        assert!(blank.record(0.1));
        assert!(blank.record(0.95));
        let states: Vec<bool> = (0..4).map(|_| blank.record(0.1)).collect();
        assert_eq!(states, [true, true, false, false]);
    }

    #[test]
    fn outputs_are_evenly_spaced_whatever_the_compute_time() {
        let mut s = Schedule::new();
        let spacing = 1.0 / 60.0;
        let mut all = Vec::new();
        // pairs become ready every 1/30 s, with jitter in the compute time
        for (i, jitter) in [0.004, 0.001, 0.007, 0.002, 0.005].iter().enumerate() {
            all.extend(s.place(i as f64 / 30.0 + jitter, spacing, 2));
        }
        for pair in all.windows(2) {
            assert!(pair[1] - pair[0] >= spacing - 1e-12, "{all:?}");
        }
        // and it does not drift later than the jitter makes necessary
        assert!(all.last().unwrap() - (4.0 / 30.0 + spacing) < 0.008);
    }

    /// The case grilly-live was measured in: a 30 fps player on a 75 Hz
    /// display delivers frames 2, 2, 2, 4 ticks apart, each pair is ready
    /// 27 ms after its frame arrives, and the frame-time estimate runs 5%
    /// high for a second (as it does after a few skipped frames). Before
    /// the schedule could catch up, the excess stayed: the first output of
    /// a pair was due a median 46 ms after it was ready, 83 ms with a
    /// faster generator, and nothing but a run of long gaps brought it back.
    #[test]
    fn slack_no_pair_needs_drains_away() {
        let mut s = Schedule::new();
        let arrivals = ticks(&[2, 2, 2, 4], 75.0, 120);
        let (mut leads, mut dues) = (Vec::new(), Vec::new());
        for (i, &t) in arrivals.iter().enumerate() {
            let interval = if i < 30 { 0.035 } else { 1.0 / 30.0 };
            let ready = t + 0.027;
            let due = s.place(ready, interval / 2.0, 2);
            assert!(due[0] >= ready, "pair {i} due before it was ready");
            leads.push(due[0] - ready);
            dues.extend(due);
        }
        // the lead left is what the cadence needs: zero after each long gap,
        // and three short gaps' worth (3 x 6.7 ms) before it
        let tail = &leads[leads.len() - 16..];
        let least = tail.iter().copied().fold(f64::INFINITY, f64::min);
        let most = tail.iter().copied().fold(0.0, f64::max);
        assert!(least < 0.001, "slack left over: {tail:?}");
        assert!(most < 0.021, "lead larger than the cadence needs: {tail:?}");
        // and catching up never brings two outputs much closer than the spacing
        for pair in dues.windows(2) {
            assert!(pair[1] - pair[0] >= (1.0 - CATCH_UP) / 60.0 - 1e-12);
        }
    }

    #[test]
    fn a_late_pair_restarts_the_rhythm_instead_of_queueing_behind_it() {
        let mut s = Schedule::new();
        s.place(0.0, 1.0 / 60.0, 2);
        let due = s.place(1.0, 1.0 / 60.0, 2);
        assert_eq!(due[0], 1.0);
        assert_eq!(s.now(1.0), due[1]); // a held frame never goes back in time
    }
}
