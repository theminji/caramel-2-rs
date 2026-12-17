# Caramel-2 in Rust

Local English text-to-speech using [Cloudy](https://cloudy.so)’s [Caramel-2](https://github.com/naklecha/caramel-2) checkpoint. This fork replaces the Python and MLX implementation with a Rust library, CLI and loopback web server. The acoustic model and vocoder run through LibTorch using `tch`. You can generate 48 kHz, 24-bit mono WAV files or stream samples from Rust.

![Caramel-2](cover.png)

## Performance on the same GPU

On an RTX 4060 Laptop GPU, the Rust release generated **10% more audio per second** than the original Python/MLX engine at the default best-of-four setting. The first streaming chunk arrived in **71 ms versus 90 ms**. Peak GPU memory fell from 5.53 to 3.14 GiB, while peak host RAM rose from 1.55 to 4.58 GiB.

![Rust vs Python MLX. Audio throughput relative to playback speed was 2.43× vs 2.30× for one take, 1.56× vs 1.42× for best of four, and 4.40× vs 4.32× for streaming.](benchmarks/comparison.svg)

### Average time to save a WAV

The five-word prompt took about the same time in both engines. For longer prompts, some of the time difference comes from the length of the generated speech. For example, the 32-word best-of-four clips averaged 7.81 seconds in Rust and 9.17 seconds in MLX. The chart accounts for that difference by measuring audio seconds per second of work.

| Prompt | Rust · 1 take | MLX · 1 take | Rust · best of 4 | MLX · best of 4 |
| --- | ---: | ---: | ---: | ---: |
| 5 words | 0.85 s | 0.84 s | 1.31 s | 1.29 s |
| 14 words | 1.37 s | 1.52 s | 2.00 s | 2.31 s |
| 32 words | 3.27 s | 4.21 s | 5.04 s | 6.50 s |

<details>
<summary>Benchmark setup, prompts and raw measurements</summary>

Both engines ran separately on the same Linux laptop with a Core i7-13620H and an 8 GB RTX 4060 Laptop GPU. The [Rust release build](https://github.com/theminji/caramel-2-rs/tree/b502f52b349bd514ce481abff6e09d5de0a40545) used LibTorch 2.11.0 (CUDA 13.0). The [original Python implementation](https://github.com/naklecha/caramel-2/blob/f44268ee688ffb1d857c65905e0e35a5e5dd30f8/caramel.py) used Python 3.12 and MLX 0.32.5 (CUDA 12). This compares the two software stacks on CUDA. [Upstream’s M3 Pro measurements](https://github.com/naklecha/caramel-2/blob/f44268ee688ffb1d857c65905e0e35a5e5dd30f8/README.md#how-fast-it-is) cover Apple Silicon separately.

- **WAV generation** used the same checkpoint, female voice, normal tone, 16 steps and default guidance. Each engine stayed loaded for one warm-up round and six measured rounds with starting seeds 697–702. The table reports mean engine time including decoding, selection, mastering with FFmpeg and writing the WAV. Model loading is excluded.
- **Throughput** divides total returned audio seconds by total elapsed seconds for each mode. Best of four counts only the selected take. Clip lengths vary because the engines sample differently.
- **Streaming** used the 14-word prompt, seven steps and seed 697. First audio measures the mean time until the API returned 320 ms of samples, excluding playback.
- **Memory** covers the whole process lifetime, including loading and warm-up. GPU memory is the largest per-process reading sampled with `nvidia-smi` every 50 ms. Short spikes may be missed. Host memory is Linux’s resident high-water mark (`VmHWM`). The peaks can occur at different times.

| Words | Prompt |
| ---: | --- |
| 5 | Hello, how are you today? |
| 14 | I was going to call you yesterday, but I left my phone at home. |
| 32 | We walked down to the station just before sunset, and by the time we got there, the last train had already left, so we took the long way home together on foot. |

[Download per-run timings and audio lengths](benchmarks/runs.csv). Round zero is the excluded warm-up.

</details>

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
- Pause hints are `<p:200>`, `<p:500>` and `<p:900>`. Timing varies. Short prompts usually work best.

## Automatic text preprocessing

**This Rust fork adds an English text preprocessor.** The [original Caramel-2 tokenizer](https://github.com/naklecha/caramel-2/blob/f44268ee688ffb1d857c65905e0e35a5e5dd30f8/caramel.py#L51-L67) handles whitespace and pause tags but leaves dates, numbers and symbols as typed. Here the CLI, web page and Rust API (including streaming) automatically expand them before tokenization.

| Input | Spoken text |
| --- | --- |
| `2026-12-17` or `12/17/2026` | December seventeenth twenty twenty six |
| `1,250` | one thousand two hundred fifty |
| `$5.50` | five dollars and fifty cents |
| `-3.05%` | minus three point zero five percent |
| `#007` | number zero zero seven |
| `2 + 3 = 5` | two plus three equals five |
| `20°C & 68°F` | twenty degrees Celsius and sixty eight degrees Fahrenheit |

Use `YYYY-MM-DD` or US `M/D/YYYY` for dates. Pause tags like `<p:500>` stay intact. For ambiguous expressions, spell out the intended reading. For example, `/` outside a date reads as “slash”.

The [preprocessor](src/preprocess.rs) uses only the Rust standard library and borrows unchanged text without allocating. In a local optimized microbenchmark, expanding `On 2026-12-17, pay $5.50 & save 10%.` took about **0.2 µs** per call (median of seven batches of 500,000 calls, excluding tokenization and synthesis).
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
