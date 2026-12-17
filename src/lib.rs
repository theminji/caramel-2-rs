//! Local Caramel-2 inference using Cloudy's original safetensors.
mod audio;
mod model;
mod preprocess;
mod vocoder;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Instant, SystemTime},
};
use tch::{Device, Kind, Tensor};
use tokenizers::Tokenizer;

pub const RATE: u32 = 48000;
const STYLES: [(&str, &str); 6] = [
    ("normal", ""),
    (
        "thinking",
        "thoughtful and warm, speaking clearly with little pauses",
    ),
    ("happy", "warm, smiling, cheerful tone"),
    (
        "excited",
        "joyful, warm and animated, speaking clearly at an easy pace",
    ),
    ("serious", "serious, lower pitched, slow and restrained"),
    (
        "shout",
        "shouting loudly, projecting the voice over a long distance",
    ),
];

#[derive(clap::Args, Deserialize, Debug)]
#[serde(default)]
pub struct Options {
    /// caramel-2-female or caramel-2-male
    #[arg(short, long, default_value = "caramel-2-female")]
    pub voice: String,
    /// normal, thinking, happy, excited, serious or shout
    #[arg(long = "tone", default_value = "normal")]
    pub style: String,
    /// cosine125_180, cosine130_185, linear120_185 or flat125
    #[arg(long, default_value = "cosine125_180")]
    pub schedule: String,
    #[arg(long, default_value_t = 697, allow_negative_numbers = true)]
    pub seed: i64,
    /// Flow steps per patch (2–256)
    #[arg(long, default_value_t = 16)]
    pub steps: i64,
    /// Generate 1–4 takes and keep the highest-scoring one
    #[arg(long, default_value_t = 4)]
    pub best_of: i64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            voice: "caramel-2-female".into(),
            style: "normal".into(),
            schedule: "cosine125_180".into(),
            seed: 697,
            steps: 16,
            best_of: 4,
        }
    }
}
impl Options {
    pub fn validate(&self, text: &str) -> Result<()> {
        ensure!(!text.trim().is_empty(), "there is no text to speak");
        ensure!(
            matches!(self.voice.as_str(), "caramel-2-female" | "caramel-2-male"),
            "unknown voice"
        );
        ensure!(STYLES.iter().any(|s| s.0 == self.style), "unknown tone");
        ensure!(
            matches!(
                self.schedule.as_str(),
                "cosine125_180" | "cosine130_185" | "linear120_185" | "flat125"
            ),
            "unknown schedule"
        );
        ensure!((2..=256).contains(&self.steps), "steps must be 2 to 256");
        ensure!((1..=4).contains(&self.best_of), "best-of must be 1 to 4");
        Ok(())
    }
}

fn encode(tok: &Tokenizer, text: &str, opt: &Options) -> Result<Vec<i64>> {
    opt.validate(text)?;
    let style = STYLES.iter().find(|s| s.0 == opt.style).unwrap().1;
    let prompt = if style.is_empty() {
        text.to_owned()
    } else {
        format!("({style}){text}")
    };
    let normalized = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut rest = normalized.as_str();
    let mut ids = vec![1];
    let chunk = |s: &str, ids: &mut Vec<i64>| -> Result<()> {
        if !s.trim().is_empty() {
            let tokens = tok
                .encode(preprocess::normalize(s.trim()).as_ref(), false)
                .map_err(anyhow::Error::from_boxed)?;
            ids.extend(tokens.get_ids().iter().map(|&x| i64::from(x)));
        }
        Ok(())
    };
    for (pos, _) in normalized.match_indices("<p:") {
        let tail = &normalized[pos..];
        if let Some(index) = ["<p:200>", "<p:500>", "<p:900>"]
            .iter()
            .position(|tag| tail.starts_with(tag))
        {
            chunk(&rest[..rest.len() - tail.len()], &mut ids)?;
            ids.push(73442 + index as i64);
            rest = &tail[7..];
        }
    }
    chunk(rest, &mut ids)?;
    ids.push(101);
    Ok(ids)
}

pub struct CaramelEngine {
    model: model::Model,
    tokenizer: Tokenizer,
    vocoder: model::Weights,
}
pub struct Recording {
    pub path: PathBuf,
    pub duration: f64,
    pub elapsed: f64,
}

impl CaramelEngine {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let device = Device::cuda_if_available();
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(anyhow::Error::from_boxed)
            .context("load tokenizer.json (see README for weights)")?;
        let model = model::Model::new(dir, device)?;
        let vocoder = model::load(&dir.join("vocoder.safetensors"), device, Kind::Float)?;
        Ok(Self {
            model,
            tokenizer,
            vocoder,
        })
    }
    pub fn new() -> Result<Self> {
        Self::load(if Path::new("model.safetensors").exists() {
            "."
        } else {
            "weights"
        })
    }
    /// Send unmastered 48 kHz mono chunks to a callback as they become available.
    pub fn stream(
        &self,
        text: &str,
        voice: &str,
        mut send: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let opt = Options {
            voice: voice.into(),
            steps: 7,
            best_of: 1,
            ..Default::default()
        };
        let ids = encode(&self.tokenizer, text, &opt)?;
        let mut state = vocoder::State::default();
        let mut pending = Vec::new();
        self.model.patches(&ids, &opt, |patch| {
            pending.push(patch.shallow_clone());
            if pending.len() == 2 {
                send(&state.decode(&self.vocoder, &Tensor::cat(&pending, 1))?)?;
                pending.clear();
            }
            Ok(())
        })?;
        if let Some(x) = pending.first() {
            send(&state.decode(&self.vocoder, x)?)?
        }
        Ok(())
    }
    pub fn generate(&self, text: &str, opt: &Options, output: Option<&Path>) -> Result<Recording> {
        let start = Instant::now();
        let ids = encode(&self.tokenizer, text, opt)?;
        let mut patches = Vec::new();
        let ends = self.model.patches(&ids, opt, |x| {
            patches.push(x.shallow_clone());
            Ok(())
        })?;
        let all = Tensor::cat(&patches, 1);
        let mut candidates = Vec::new();
        for (i, end) in ends.iter().enumerate() {
            let latents =
                all.narrow(0, i as i64, 1)
                    .narrow(1, 0, 4 * end.unwrap_or(patches.len()) as i64);
            let mut wav = Vec::new();
            let mut state = vocoder::State::default();
            for part in latents.split(64, 1) {
                wav.extend(state.decode(&self.vocoder, &part)?)
            }
            candidates.push((latents, wav, end.is_some()));
        }
        let reference = &self.model.voices[&format!("{}.vec", opt.voice)];
        let best = audio::best(&candidates, reference)?;
        let wav = audio::master(&candidates[best].1)?;
        let path = output_path(output, &opt.voice)?;
        fs::create_dir_all(path.parent().unwrap())?;
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: RATE,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec)?;
        for &sample in &wav {
            writer.write_sample((sample * 8388607.).round() as i32)?
        }
        writer.finalize()?;
        Ok(Recording {
            path,
            duration: wav.len() as f64 / RATE as f64,
            elapsed: start.elapsed().as_secs_f64(),
        })
    }
}
fn output_path(output: Option<&Path>, voice: &str) -> Result<PathBuf> {
    let dir = Path::new("generations");
    let Some(path) = output else {
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)?
            .as_nanos();
        return Ok(dir.join(format!("{voice}_{stamp}.wav")));
    };
    let mut p = if path.is_absolute() {
        path.to_owned()
    } else {
        dir.join(path.file_name().context("missing filename")?)
    };
    if !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")) {
        p.as_mut_os_string().push(".wav")
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pause_tokens() {
        let tok = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        assert_eq!(
            encode(&tok, "  <p:200>\n<p:500><p:900> ", &Options::default()).unwrap(),
            [1, 73442, 73443, 73444, 101]
        );
    }
    #[test]
    fn invalid_prompts() {
        let mut opt = Options::default();
        assert!(opt.validate(" \t").is_err());
        opt.best_of = 5;
        assert!(opt.validate("Hi").is_err());
        opt.best_of = 1;
        opt.steps = 1;
        assert!(opt.validate("Hi").is_err());
        opt.steps = 16;
        opt.voice = "unknown".into();
        assert!(opt.validate("Hi").is_err());
    }
    #[test]
    fn output_names() {
        assert_eq!(
            output_path(Some(Path::new("../hello")), "").unwrap(),
            Path::new("generations/hello.wav")
        );
        assert_eq!(
            output_path(Some(Path::new("/tmp/test.WAV")), "").unwrap(),
            Path::new("/tmp/test.WAV")
        );
    }
    #[test]
    #[ignore = "requires Caramel-2 weights"]
    fn real_speech() -> Result<()> {
        let engine = CaramelEngine::new()?;
        let ids = |text| encode(&engine.tokenizer, text, &Options::default());
        assert_eq!(
            ids("On 2026-12-17, <p:500> pay $5 & save 10%.")?,
            ids(
                "On December seventeenth twenty twenty six, <p:500> pay five dollars and save ten percent."
            )?
        );
        let mut samples = Vec::new();
        engine.stream("Hello, this is a test.", "caramel-2-female", |chunk| {
            assert!(matches!(chunk.len(), 7680 | 15360));
            samples.extend_from_slice(chunk);
            Ok(())
        })?;
        assert!(samples.len() >= 30720 && samples.iter().all(|s| s.is_finite()));
        assert!(samples.iter().any(|s| s.abs() > 0.05));
        let opt = Options {
            voice: "caramel-2-male".into(),
            best_of: 2,
            style: "happy".into(),
            ..Default::default()
        };
        let rec = engine.generate("Good morning. <p:500> How are you today?", &opt, None)?;
        let mut reader = hound::WavReader::open(&rec.path)?;
        assert_eq!(
            (
                reader.spec().sample_rate,
                reader.spec().bits_per_sample,
                reader.spec().channels
            ),
            (48000, 24, 1)
        );
        assert!(rec.duration > 0.6 && rec.duration < 10.);
        let peak = reader
            .samples::<i32>()
            .map(|s| s.unwrap().abs())
            .max()
            .unwrap();
        assert!((100000..=7200000).contains(&peak));
        fs::remove_file(rec.path)?;
        Ok(())
    }
    #[test]
    #[ignore = "requires Caramel-2 vocoder"]
    fn continuous_vocoder() -> Result<()> {
        let w = model::load(
            Path::new("weights/vocoder.safetensors"),
            Device::cuda_if_available(),
            Kind::Float,
        )?;
        let x = Tensor::randn([1, 12, 64], (Kind::Float, Device::cuda_if_available()));
        let full = vocoder::State::default().decode(&w, &x)?;
        let mut state = vocoder::State::default();
        let mut chunks = state.decode(&w, &x.narrow(1, 0, 8))?;
        chunks.extend(state.decode(&w, &x.narrow(1, 8, 4))?);
        assert_eq!(chunks.len(), full.len());
        let rms = (chunks
            .iter()
            .zip(full)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / chunks.len() as f32)
            .sqrt();
        assert!(rms < 1e-4, "chunk error {rms}");
        Ok(())
    }
}
