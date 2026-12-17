use crate::RATE;
use anyhow::{Result, ensure};
use ebur128::{EbuR128, Mode};
use std::{
    io::Write,
    process::{Command, Stdio},
};
use tch::{Kind, Tensor};

pub fn percentile(values: &mut [f64], p: f64) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let i = (values.len() - 1) as f64 * p;
    values[i.floor() as usize] * (1. - i.fract()) + values[i.ceil() as usize] * i.fract()
}

// Second-order sections from the original 48 kHz Butterworth filters (a0 = 1).
const VOICE: [[f64; 5]; 3] = [
    [
        0.006943801821902066,
        0.013887603643804132,
        0.006943801821902066,
        -1.5005972555873819,
        0.6588804861803759,
    ],
    [1., 0., -1., -1.634420290156887, 0.6382977865575415],
    [1., -2., 1., -1.9897271723243035, 0.9898386792150385],
];
const MID: [[f64; 5]; 3] = [
    [
        0.006561986773132765,
        0.01312397354626553,
        0.006561986773132765,
        -1.5134523924469516,
        0.6702929876557594,
    ],
    [1., 0., -1., -1.6374732201197375, 0.6447648420403876],
    [1., -2., 1., -1.9810974239501877, 0.9814944027499259],
];
fn filter(x: &[f32], sections: &[[f64; 5]]) -> Vec<f64> {
    let mut data: Vec<_> = x.iter().map(|&s| s as f64).collect();
    for &[b0, b1, b2, a1, a2] in sections {
        let (mut z1, mut z2) = (0., 0.);
        for sample in &mut data {
            let y = b0 * *sample + z1;
            z1 = b1 * *sample - a1 * y + z2;
            z2 = b2 * *sample - a2 * y;
            *sample = y;
        }
    }
    data
}

fn frames(wav: &[f32], sections: &[[f64; 5]]) -> (Tensor, Tensor) {
    let frames = Tensor::from_slice(&filter(wav, sections)).unfold(0, 1440, 480);
    let rms = frames.square().mean_dim(-1, false, Kind::Double).sqrt();
    (frames, rms)
}
fn quantile(x: &Tensor, p: f64) -> Tensor {
    x.quantile_scalar(p, None, false, "linear")
}
fn clarity(wav: &[f32]) -> f64 {
    let (frames, rms) = frames(wav, &VOICE);
    let threshold = (0.25 * (quantile(&rms, 0.9).double_value(&[]) + 1e-8)).max(0.012);
    let voiced = frames.index_select(0, &rms.gt(threshold).nonzero().view([-1]));
    if voiced.size()[0] < 4 {
        return -2.2;
    }
    let centered = &voiced - voiced.mean_dim(-1, true, Kind::Double);
    let ac = centered
        .fft_rfft(4096, -1, "backward")
        .abs()
        .square()
        .fft_irfft(4096, -1, "backward");
    let (peaks, lags) = (ac.narrow(1, 120, 618) / (ac.narrow(1, 0, 1) + 1e-8)).max_dim(1, false);
    let fry = (lags + 120).gt(607).mean(Kind::Double).double_value(&[]);
    2.6 * quantile(&peaks, 0.5).double_value(&[]) - 2.2 * fry
}
fn bleed(wav: &[f32]) -> f64 {
    let (_, mut rms) = frames(wav, &MID);
    let n = rms.size()[0];
    if n > 40 {
        rms = rms.narrow(0, 15, n - 30)
    }
    let quiet = rms.masked_select(&rms.le_tensor(&quantile(&rms, 0.35)));
    let ratio = quantile(&quiet, 0.75) / (quantile(&rms, 0.9) + 1e-8);
    (ratio.double_value(&[]) - 0.03).max(0.)
}
fn similarity(latents: &Tensor, reference: &Tensor) -> f64 {
    let mut flat = latents.view([-1, 64]).to_kind(Kind::Float);
    if flat.size()[0] > 4 {
        let norms = flat.square().sum_dim_intlist(-1, false, Kind::Float).sqrt();
        flat = flat.index_select(
            0,
            &norms
                .ge_tensor(&quantile(&norms, 0.25))
                .nonzero()
                .view([-1]),
        );
    }
    let avg = flat.mean_dim(0, false, Kind::Float);
    Tensor::cosine_similarity(&avg, &reference.to_kind(Kind::Float), 0, 1e-8).double_value(&[])
}
pub fn best(candidates: &[(Tensor, Vec<f32>, bool)], reference: &Tensor) -> Result<usize> {
    ensure!(
        candidates
            .iter()
            .all(|(_, wav, _)| wav.iter().all(|x| x.is_finite())),
        "non-finite audio"
    );
    if candidates.len() == 1 {
        return Ok(0);
    }
    let clean = candidates.iter().any(|x| x.2);
    let mut durations: Vec<_> = candidates
        .iter()
        .filter(|x| !clean || x.2)
        .map(|x| x.1.len() as f64 / RATE as f64)
        .collect();
    let median = percentile(&mut durations, 0.5);
    let mut winner = 0;
    let mut highest = f64::NEG_INFINITY;
    for (i, (latent, wav, stopped)) in candidates.iter().enumerate() {
        if wav.len() < 5760 {
            continue;
        }
        let deviation = (wav.len() as f64 / RATE as f64 - median).abs() / median.max(1.);
        let score = clarity(wav) - 3.5 * bleed(wav) + 1.6 * similarity(latent, reference)
            - 2.2 * deviation
            - if *stopped { 0. } else { 3.5 };
        if score > highest {
            highest = score;
            winner = i
        }
    }
    Ok(winner)
}

fn ffmpeg(args: &[&str], data: Vec<u8>) -> Result<Vec<u8>> {
    let mut child = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    // Drain stdout while feeding stdin to avoid filling both pipes.
    let writer = std::thread::spawn(move || stdin.write_all(&data));
    let output = child.wait_with_output()?;
    writer.join().unwrap()?;
    ensure!(output.status.success(), "FFmpeg failed to condition audio");
    Ok(output.stdout)
}
fn peak(x: &[f64]) -> f64 {
    x.iter().fold(0f64, |p, s| p.max(s.abs()))
}
fn condition(x: &[f64]) -> Result<Vec<f64>> {
    let scale = (0.8 / peak(x)).min(1.);
    let bytes = x
        .iter()
        .flat_map(|s| ((s * scale) as f32).to_le_bytes())
        .collect();
    let encoded = match ffmpeg(
        &[
            "-f",
            "f32le",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-i",
            "-",
            "-c:a",
            "libopus",
            "-application",
            "voip",
            "-b:a",
            "48k",
            "-frame_duration",
            "20",
            "-vbr",
            "on",
            "-f",
            "ogg",
            "-",
        ],
        bytes,
    ) {
        Err(e)
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) =>
        {
            return Ok(x.to_vec());
        }
        other => other?,
    };
    let raw = ffmpeg(
        &[
            "-f", "ogg", "-c:a", "libopus", "-i", "-", "-f", "f32le", "-ar", "48000", "-ac", "1",
            "-",
        ],
        encoded,
    )?;
    Ok(raw
        .chunks_exact(4)
        .take(x.len())
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64 / scale)
        .collect())
}
fn loudness(x: &[f64]) -> Result<f64> {
    let mut meter = EbuR128::new(1, RATE, Mode::I)?;
    meter.add_frames_f64(x)?;
    if x.len() < 19200 {
        meter.add_frames_f64(&vec![0.; 19200 - x.len()])?
    }
    Ok(meter.loudness_global()?)
}
fn db(gain: f64) -> f64 {
    10f64.powf(gain / 20.)
}
fn limit(y: &[f64], gain: f64) -> Vec<f64> {
    let trim: Vec<_> = y
        .chunks(48)
        .map(|c| (-1.35 - gain - 20. * peak(c).log10()).min(0.))
        .collect();
    if trim.iter().all(|&v| v == 0.) {
        return y.iter().map(|s| s * db(gain)).collect();
    }
    let n = trim.len();
    let held: Vec<_> = (0..n)
        .map(|i| {
            trim[i.saturating_sub(32)..(i + 13).min(n)]
                .iter()
                .copied()
                .fold(0., f64::min)
        })
        .collect();
    let kernel: Vec<_> = (-10..=10).map(|i| (-(i * i) as f64 / 32.).exp()).collect();
    let sum = kernel.iter().sum::<f64>();
    let smooth: Vec<_> = (0..n)
        .map(|i| {
            kernel
                .iter()
                .enumerate()
                .map(|(j, k)| k * held[(i + j).saturating_sub(10).min(n - 1)])
                .sum::<f64>()
                / sum
        })
        .collect();
    y.iter()
        .enumerate()
        .map(|(i, s)| {
            let j = i / 48;
            let env = smooth[j] + (smooth[(j + 1).min(n - 1)] - smooth[j]) * (i % 48) as f64 / 48.;
            s * db(gain + env)
        })
        .collect()
}
pub fn master(x: &[f32]) -> Result<Vec<f32>> {
    if x.iter().all(|s| s.abs() < 0.001) {
        return Ok(x.to_vec());
    }
    let w = std::f64::consts::TAU * 2700. / RATE as f64;
    let a = db(0.5);
    let alpha = w.sin() / 1.6;
    let m = -2. * w.cos();
    let d = 1. + alpha / a;
    let y = filter(
        x,
        &[
            [
                0.9933578327104298,
                -1.9867156654208595,
                0.9933578327104298,
                -1.9866715465479383,
                0.9867597842937811,
            ],
            [
                (1. + alpha * a) / d,
                m / d,
                (1. - alpha * a) / d,
                m / d,
                (1. - alpha / a) / d,
            ],
        ],
    );
    let y = condition(&y)?;
    let before = loudness(&y)?;
    let mut gain = if before > -55. {
        (-16. - before).min(24.)
    } else {
        0.
    };
    let mut out = Vec::new();
    for _ in 0..3 {
        out = limit(&y, gain);
        let delta = -16. - loudness(&out)?;
        if !delta.is_finite() || before <= -55. || gain >= 24. || delta < 0.06 {
            break;
        }
        gain = (gain + delta).min(24.);
    }
    let scale = (db(-1.35) / peak(&out)).min(1.);
    Ok(out.into_iter().map(|s| (s * scale) as f32).collect())
}

#[test]
fn silence_and_transients() {
    assert_eq!(master(&[0.; 64]).unwrap(), vec![0.; 64]);
    let mut samples = vec![0.01; 48000];
    samples[24000] = 1.;
    let out = limit(&samples, 6.);
    assert!(peak(&out) < 0.86);
    assert!((out[0] - 0.01 * db(6.)).abs() < 1e-8);
}
#[test]
fn prefer_clean_stop() {
    let reference = Tensor::ones([64], tch::kind::FLOAT_CPU);
    let candidate = |stop| (reference.repeat([1, 8, 1]), vec![0.; 9600], stop);
    assert_eq!(
        best(&[candidate(false), candidate(true)], &reference).unwrap(),
        1
    );
}
