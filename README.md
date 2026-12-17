# Caramel-2 in Rust

Local English text-to-speech using [Cloudy](https://cloudy.so)’s [Caramel-2](https://github.com/naklecha/caramel-2) checkpoint. This fork replaces the Python and MLX implementation with a Rust library, CLI and loopback web server. The acoustic model and vocoder run through LibTorch using `tch`. You can generate 48 kHz, 24-bit mono WAV files or stream samples from Rust.

![Caramel-2](cover.png)

## Build on Linux

Use current stable Rust, a C++17 compiler, and **LibTorch 2.11**. For CUDA, use a CUDA-enabled LibTorch build and a GPU supporting BF16. CPU inference uses float32 and needs more system memory. Install FFmpeg with libopus for the original voice conditioning pass. When FFmpeg is absent, the engine skips that pass and still applies EQ, loudness normalization and limiting.

If you already have LibTorch, set `LIBTORCH` to its absolute directory containing `include/` and `lib/`. Alternatively, install the CPU library via a PyTorch wheel with [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/theminji/caramel-2-rs.git
cd caramel-2-rs
uv venv --python 3.13
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
export LIBTORCH="$(.venv/bin/python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')"
cargo build --release --locked --bins
```

For NVIDIA, substitute a matching CUDA wheel, for example change `cpu` to `cu130` for CUDA 13.0. Keep `LIBTORCH` set when running Cargo. Linux builds embed that library path. The binaries run without a Python interpreter.

Download the [checkpoint](https://huggingface.co/naklecha/caramel-2) once (about 2.4 GB). Run commands from the project directory. The engine checks the current directory for `model.safetensors` before falling back to `weights/`.

```sh
uvx --from huggingface_hub hf download naklecha/caramel-2 \
  config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors \
  --local-dir weights
```

## Generate speech

```sh
./target/release/caramel-2 "Hey, um... I'm Caramel."
./target/release/caramel-2 -v caramel-2-male --tone happy -o morning.wav \
  "Good morning. <p:500> How are you today?"
./target/release/caramel-2 --best-of 1 --steps 10 --seed 42 "Wait, seriously?"
```

Files go into `generations/` unless you supply an absolute output path. An explicit output name replaces any existing file. The default is four parallel takes ranked by clarity, pause noise, speaker similarity, duration and whether the model stopped cleanly. Use `--best-of 1` for faster feedback.

- Voices are `caramel-2-female` (default) and `caramel-2-male`.
- Tones are `normal`, `thinking`, `happy`, `excited`, `serious` and `shout`.
- Pause hints are `<p:200>`, `<p:500>` and `<p:900>`. Timing varies. Short prompts and numbers written as words usually work best.
- Use `--help` for guidance schedules and sampling options. LibTorch and MLX use different random generators, so the same seed can produce different audio.

## Local web page

Run `./target/release/web` and visit [127.0.0.1:7860](http://127.0.0.1:7860). Use `--port` to change the port. The server keeps one model loaded and handles one request at a time. The page lists WAV files in `generations/`.

## Rust API

```rust
use caramel_2::{CaramelEngine, Options};

fn main() -> anyhow::Result<()> {
    let engine = CaramelEngine::new()?;
    let recording = engine.generate("Hello!", &Options::default(), None)?;
    println!("{}", recording.path.display());

    engine.stream("Welcome back.", "caramel-2-female", |samples| {
        // Send 48 kHz mono f32 samples to an audio sink here.
        println!("Received {} samples", samples.len());
        Ok(())
    })
}
```

Streaming uses seven flow steps, a single take and 320 ms chunks with a possible 160 ms final chunk. It skips mastering and writes no file. Use `CaramelEngine::load(path)` for another checkpoint directory.

## Verification

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
# Include synthesis and streaming continuity tests after downloading weights
cargo test --locked -- --include-ignored --test-threads=1
```

Set `CUDA_VISIBLE_DEVICES=""` to force CPU inference. On machines with many CPU threads, try `OMP_NUM_THREADS=4`.

## License

Apache 2.0. This is a modified implementation of Caramel-2 by [Cloudy](https://cloudy.so), distilled from VoxCPM2 by OpenBMB. Keep [LICENSE](LICENSE) and [NOTICE](NOTICE) when redistributing. The checkpoint is downloaded separately.
