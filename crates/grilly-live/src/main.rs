//! `grilly-live`: frame generation for any window.

#[cfg(not(windows))]
fn main() {
    eprintln!(
        "grilly-live captures windows through Windows' capture API; it runs on Windows only."
    );
    std::process::exit(2);
}

#[cfg(windows)]
fn main() {
    use grilly_live::windows::run;

    let options = match cli::parse(std::env::args().skip(1)) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{}", cli::USAGE);
            return;
        }
        Err(message) => {
            eprintln!("grilly-live: {message}\n\n{}", cli::USAGE);
            std::process::exit(2);
        }
    };
    match run(options) {
        Ok(s) => {
            let per = |n: u64| n as f64 / s.seconds.max(1e-9);
            println!(
                "{:?}: {} frames captured ({:.1} fps) at {}x{}, {} generated, {} shown ({:.1} fps), \
                 {} late, {} dropped, {:.1} ms of work per captured frame, in {:.1} s ({})",
                s.title,
                s.captured,
                per(s.captured),
                s.width,
                s.height,
                s.generated,
                s.presented,
                per(s.presented),
                s.late,
                s.dropped,
                s.work_ms,
                s.seconds,
                if s.zero_copy {
                    "frames in shared textures"
                } else {
                    "frames through system memory"
                }
            );
        }
        Err(message) => {
            eprintln!("grilly-live: {message}");
            std::process::exit(1);
        }
    }
}

#[cfg(windows)]
mod cli {
    use std::path::PathBuf;

    use grilly_live::windows::{MethodChoice, Options, Target};

    pub const USAGE: &str = "\
grilly-live: frame generation for any window

Captures a window, generates the frames between the ones it shows, and
displays the result in a click-through overlay on top of it.

USAGE
    grilly-live (--follow | --title TEXT | --hwnd HANDLE | --foreground [SECONDS]) [OPTIONS]

WHICH WINDOW
    --follow               whatever window is in front, switching when you
                           bring another to the front
    --title TEXT           the first visible window whose title contains TEXT
    --hwnd HANDLE          a window handle (decimal, or hex with 0x)
    --foreground [SECONDS] the window in front after SECONDS (default 3)

OPTIONS
    --method motion|rife   motion: block matching, the default and fastest
                           rife: the learned network (needs its weights)
    --scale S              RIFE flow scale: 0.25, 0.5 (default) or 1
    --weights PATH         RIFE weights; default: grilly's cache
                           (see tools/fetch_rife.py)
    --factor N             frame-rate multiple (default 2)
    --seconds S            stop after S seconds
    --frames N             stop after N captured frames
    --no-overlay           capture and generate but show nothing (to measure)
    --always-show          keep the overlay up when the window is not in front
    --via-memory           cross between Direct3D and the GPU through system
                           memory even where textures can be shared
    --mark                 stamp a square on every frame shown: magenta on
                           generated frames, green on source frames
    --quiet                no statistics line each second

Ctrl+Alt+G, Ctrl+C, or closing the window stops it.";

    /// Where grilly.video.rife.default_weights() looks.
    fn default_weights() -> PathBuf {
        if let Some(path) = std::env::var_os("GRILLY_RIFE_WEIGHTS") {
            return path.into();
        }
        let cache = std::env::var_os("GRILLY_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
                PathBuf::from(home.unwrap_or_default())
                    .join(".cache")
                    .join("grilly")
            });
        cache.join("rife").join("rife-v4.26.safetensors")
    }

    fn number<T: std::str::FromStr>(flag: &str, value: Option<String>) -> Result<T, String> {
        let value = value.ok_or_else(|| format!("{flag} needs a value"))?;
        value
            .parse()
            .map_err(|_| format!("{flag}: cannot read {value:?}"))
    }

    /// The options, or None for --help.
    pub fn parse(args: impl Iterator<Item = String>) -> Result<Option<Options>, String> {
        let mut args = args.peekable();
        let (mut target, mut method, mut scale, mut weights) =
            (None, "motion".to_string(), 0.5f64, None);
        let mut options = Options {
            target: Target::Handle(0),
            method: MethodChoice::Motion,
            factor: 2,
            overlay: true,
            always_show: false,
            frames: None,
            seconds: None,
            verbose: true,
            mark: false,
            via_memory: false,
        };
        while let Some(flag) = args.next() {
            match flag.as_str() {
                "-h" | "--help" => return Ok(None),
                "--follow" => target = Some(Target::Follow),
                "--title" => target = Some(Target::Title(args.next().ok_or("--title needs text")?)),
                "--hwnd" => {
                    let text = args.next().ok_or("--hwnd needs a handle")?;
                    let handle = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
                        Some(hex) => isize::from_str_radix(hex, 16),
                        None => text.parse(),
                    };
                    target = Some(Target::Handle(
                        handle.map_err(|_| format!("--hwnd: cannot read {text:?}"))?,
                    ));
                }
                "--foreground" => {
                    let after_secs = match args.peek().and_then(|next| next.parse().ok()) {
                        Some(seconds) => {
                            args.next();
                            seconds
                        }
                        None => 3,
                    };
                    target = Some(Target::Foreground { after_secs });
                }
                "--method" => method = args.next().ok_or("--method needs motion or rife")?,
                "--scale" => scale = number("--scale", args.next())?,
                "--weights" => {
                    weights = Some(PathBuf::from(args.next().ok_or("--weights needs a path")?))
                }
                "--factor" => options.factor = number("--factor", args.next())?,
                "--seconds" => options.seconds = Some(number("--seconds", args.next())?),
                "--frames" => options.frames = Some(number("--frames", args.next())?),
                "--no-overlay" => options.overlay = false,
                "--always-show" => options.always_show = true,
                "--mark" => options.mark = true,
                "--via-memory" => options.via_memory = true,
                "--quiet" => options.verbose = false,
                other => return Err(format!("unknown argument {other:?}")),
            }
        }
        options.target =
            target.ok_or("say which window: --follow, --title, --hwnd or --foreground")?;
        options.method = match method.as_str() {
            "motion" => MethodChoice::Motion,
            "rife" => MethodChoice::Rife {
                weights: weights.unwrap_or_else(default_weights),
                scale,
            },
            other => return Err(format!("--method must be motion or rife, got {other:?}")),
        };
        Ok(Some(options))
    }
}
