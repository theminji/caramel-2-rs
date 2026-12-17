use crate::Options;
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::Path};
use tch::{Device, Kind, Tensor};

pub type Weights = HashMap<String, Tensor>;
pub fn load(path: &Path, device: Device, kind: Kind) -> Result<Weights> {
    Ok(Tensor::read_safetensors(path)?
        .into_iter()
        .map(|(name, t)| (name, t.to_device(device).to_kind(kind)))
        .collect())
}

struct Layer {
    input: Tensor,
    qkv: Tensor,
    out: Tensor,
    post: Tensor,
    gate_up: Tensor,
    down: Tensor,
}
struct Stack {
    layers: Vec<Layer>,
    norm: Tensor,
    rotary: bool,
}
type Cache = Vec<(Tensor, Tensor)>;

impl Stack {
    fn new(w: &mut Weights, name: &str, count: usize) -> Result<Self> {
        let mut layers = Vec::new();
        for i in 0..count {
            let mut take = |suffix: &str| {
                let key = format!("{name}.layers.{i}.{suffix}.weight");
                w.remove(&key).context(key)
            };
            layers.push(Layer {
                input: take("input_layernorm")?,
                qkv: Tensor::cat(
                    &[
                        take("self_attn.q_proj")?,
                        take("self_attn.k_proj")?,
                        take("self_attn.v_proj")?,
                    ],
                    0,
                ),
                out: take("self_attn.o_proj")?,
                post: take("post_attention_layernorm")?,
                gate_up: Tensor::cat(&[take("mlp.gate_proj")?, take("mlp.up_proj")?], 0),
                down: take("mlp.down_proj")?,
            });
        }
        Ok(Self {
            layers,
            norm: w
                .remove(&format!("{name}.norm.weight"))
                .context("missing final norm")?,
            rotary: name != "residual_lm",
        })
    }
    fn forward(
        &self,
        mut x: Tensor,
        rope: &(Tensor, Tensor),
        mut cache: Option<&mut Cache>,
    ) -> Tensor {
        let (batch, len, _) = x.size3().unwrap();
        let offset = cache.as_ref().map_or(0, |c| c[0].0.size()[2]);
        let cos = rope.0.narrow(0, offset, len);
        let sin = rope.1.narrow(0, offset, len);
        let rotate = |t: Tensor| {
            if !self.rotary {
                return t;
            }
            let f = t.to_kind(Kind::Float);
            let halves = f.chunk(2, -1);
            (&f * &cos + Tensor::cat(&[&(-&halves[1]), &halves[0]], -1) * &sin).to_kind(t.kind())
        };
        // The reference voice precedes the prompt, so the causal diagonal is offset.
        let mask = (cache.is_some() && len > 1)
            .then(|| Tensor::ones([len, len + offset], (Kind::Bool, x.device())).tril(offset));
        let norm = |t: &Tensor, w: &Tensor| t.rms_norm(w.size(), Some(w), 1e-5);
        for (i, l) in self.layers.iter().enumerate() {
            let parts = norm(&x, &l.input)
                .linear(&l.qkv, None::<&Tensor>)
                .split_with_sizes([2048, 256, 256], -1);
            let heads = |j: usize| parts[j].reshape([batch, len, -1, 128]).transpose(1, 2);
            let (q, mut k, mut v) = (rotate(heads(0)), rotate(heads(1)), heads(2));
            if let Some(c) = cache.as_mut() {
                let append = |old: &Tensor, new: &Tensor| {
                    Tensor::cat(&[&old.expand([batch, -1, -1, -1], false), new], 2)
                };
                k = append(&c[i].0, &k);
                v = append(&c[i].1, &v);
                c[i] = (k.shallow_clone(), v.shallow_clone());
            }
            let att = Tensor::scaled_dot_product_attention(
                &q,
                &k,
                &v,
                mask.as_ref(),
                0.,
                false,
                None,
                true,
            );
            x += att
                .transpose(1, 2)
                .reshape([batch, len, 2048])
                .linear(&l.out, None::<&Tensor>);
            let gu = norm(&x, &l.post)
                .linear(&l.gate_up, None::<&Tensor>)
                .chunk(2, -1);
            x += (gu[0].silu() * &gu[1]).linear(&l.down, None::<&Tensor>);
        }
        norm(&x, &self.norm)
    }
}

pub struct Model {
    pub voices: Weights,
    w: Weights,
    base: Stack,
    residual: Stack,
    encoder: Stack,
    decoder: Stack,
    rope: (Tensor, Tensor),
    device: Device,
    kind: Kind,
}

fn schedule(steps: i64, name: &str) -> Vec<(f64, f64, f64)> {
    let zero = ((steps + 1) / 25).max(1);
    let time = |i: i64| {
        let t = 1. - i as f64 / steps as f64;
        2. * t + (std::f64::consts::FRAC_PI_2 * t).cos() - 1.
    };
    (zero..steps)
        .map(|i| {
            let u = (i - zero) as f64 / (steps - zero - 1).max(1) as f64;
            let cosine = (1. - (std::f64::consts::PI * u).cos()) / 2.;
            let weight = match name {
                "flat125" => 1.25,
                "linear120_185" => 1.2 + 0.65 * u,
                "cosine130_185" => 1.3 + 0.55 * cosine,
                _ => 1.25 + 0.55 * cosine,
            };
            (time(i), time(i) - time(i + 1), weight)
        })
        .collect()
}

impl Model {
    pub fn new(dir: &Path, device: Device) -> Result<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let factors: Vec<f32> =
            serde_json::from_value(config["backbone"]["rope_short_factor"].clone())?;
        ensure!(
            config["model"] == "caramel-2"
                && factors.len() == 64
                && config["patch_size"] == 4
                && config["feat_dim"] == 64,
            "expected Caramel-2 weights"
        );
        let freq: Vec<_> = factors
            .iter()
            .enumerate()
            .map(|(i, f)| 10000f32.powf(-(i as f32) / 64.) / f)
            .collect();
        let angles = Tensor::arange(8192, (Kind::Float, device)).unsqueeze(1)
            * Tensor::from_slice(&freq).to_device(device).repeat([2]);
        let kind = if device.is_cuda() {
            Kind::BFloat16
        } else {
            Kind::Float
        };
        let voices = load(&dir.join("voices.safetensors"), device, kind)?;
        let mut w = load(&dir.join("model.safetensors"), device, kind)?;
        Ok(Self {
            base: Stack::new(&mut w, "base_lm", 14)?,
            residual: Stack::new(&mut w, "residual_lm", 4)?,
            encoder: Stack::new(&mut w, "feat_encoder.encoder", 12)?,
            decoder: Stack::new(&mut w, "feat_decoder.estimator.decoder", 12)?,
            w,
            voices,
            device,
            kind,
            rope: (angles.cos(), angles.sin()),
        })
    }
    fn proj(&self, x: &Tensor, name: &str) -> Tensor {
        x.linear(
            &self.w[&format!("{name}.weight")],
            self.w.get(&format!("{name}.bias")),
        )
    }
    fn times(&self, opt: &Options) -> Vec<(Tensor, f64, f64)> {
        let freq =
            (Tensor::arange(512, (Kind::Float, self.device)) * (-10000f64.ln() / 511.)).exp();
        let embed = |t: f64, name: &str| {
            let a = &freq * (1000. * t);
            let x = Tensor::cat(&[a.sin(), a.cos()], 0).to_kind(self.kind);
            let prefix = format!("feat_decoder.estimator.{name}");
            self.proj(
                &self.proj(&x, &format!("{prefix}.linear_1")).silu(),
                &format!("{prefix}.linear_2"),
            )
        };
        let delta = embed(0., "delta_time_mlp");
        schedule(opt.steps, &opt.schedule)
            .into_iter()
            .map(|(t, dt, w)| {
                (
                    (embed(t, "time_mlp") + &delta).expand([2 * opt.best_of, 1, 1024], false),
                    dt,
                    w,
                )
            })
            .collect()
    }
    pub fn patches(
        &self,
        ids: &[i64],
        opt: &Options,
        mut emit: impl FnMut(&Tensor) -> Result<()>,
    ) -> Result<Vec<Option<usize>>> {
        let b = opt.best_of;
        let voice = |key: &str| &self.voices[&format!("{}.{key}", opt.voice)];
        let cache = |k, v| {
            voice(k)
                .unbind(0)
                .into_iter()
                .zip(voice(v).unbind(0))
                .collect::<Cache>()
        };
        let (mut base, mut residual) = (cache("bk", "bv"), cache("rk", "rv"));
        let prefix = base[0].0.size()[2] + ids.len() as i64;
        ensure!(prefix < 8191, "prompt exceeds context window");
        let cap = (6 * (ids.len() as i64 - 1) + 10)
            .min(4096)
            .min(8191 - prefix);
        let emb = self.w["base_lm.embed_tokens.weight"]
            .index_select(0, &Tensor::from_slice(ids).to_device(self.device))
            .unsqueeze(0);
        let enc = self.base.forward(emb, &self.rope, Some(&mut base));
        let fusion = self.proj(
            &Tensor::cat(&[&enc, &enc.zeros_like()], -1),
            "fusion_concat_proj",
        );
        let res = self
            .residual
            .forward(fusion, &self.rope, Some(&mut residual));
        let last = |x: Tensor| x.select(1, -1).expand([b, -1], false);
        let (mut lm, mut rh) = (last(enc), last(res));
        let mut cond = Tensor::zeros([b, 4, 64], (self.kind, self.device));
        let times = self.times(opt);
        let noise = Tensor::stack(
            &(0..b)
                .map(|j| {
                    tch::manual_seed(opt.seed.wrapping_add(j));
                    Tensor::randn([cap, 4, 64], (self.kind, self.device))
                })
                .collect::<Vec<_>>(),
            1,
        );
        let mut ends = vec![None; b as usize];
        for i in 0..cap {
            let mu = Tensor::stack(
                &[
                    self.proj(&lm, "lm_to_dit_proj"),
                    self.proj(&rh, "res_to_dit_proj"),
                ],
                1,
            );
            let both = Tensor::cat(&[&mu, &mu.zeros_like()], 0);
            let cp = self
                .proj(&cond, "feat_decoder.estimator.cond_proj")
                .repeat([2, 1, 1]);
            let mut x = noise.get(i);
            for (time, dt, weight) in &times {
                let xp = self
                    .proj(&x, "feat_decoder.estimator.in_proj")
                    .repeat([2, 1, 1]);
                let seq = Tensor::cat(&[&both, time, &cp, &xp], 1);
                let hidden = self.decoder.forward(seq, &self.rope, None);
                let vel = self
                    .proj(&hidden.narrow(1, 7, 4), "feat_decoder.estimator.out_proj")
                    .chunk(2, 0);
                let p = vel[0].to_kind(Kind::Float);
                let n = vel[1].to_kind(Kind::Float);
                let sum = |t: Tensor| t.sum_dim_intlist(&[1i64, 2][..], true, Kind::Float);
                let scale = sum(p * &n) / (sum(n.square()) + 1e-8);
                let baseline = &vel[1] * scale.to_kind(self.kind);
                let guided = &baseline + (&vel[0] - &baseline) * *weight;
                x -= guided * *dt;
            }
            emit(&x)?;
            let stop = self
                .proj(&self.proj(&lm, "stop_proj").silu(), "stop_head")
                .argmax(-1, false);
            for (end, s) in ends.iter_mut().zip(Vec::<i64>::try_from(stop)?) {
                if i > 2 && s == 1 && end.is_none() {
                    *end = Some(i as usize + 1)
                }
            }
            let mut finished: Vec<_> = ends.iter().flatten().map(|&v| v as f64).collect();
            if finished.len() == ends.len()
                || (finished.len() * 2 >= ends.len()
                    && i + 1 >= (crate::audio::percentile(&mut finished, 0.5) * 1.35) as i64 + 4)
            {
                break;
            }
            cond = x;
            let cls = self.w["feat_encoder.special_token"]
                .reshape([1, 1, 1024])
                .expand([b, 1, -1], false);
            let seq = Tensor::cat(&[cls, self.proj(&cond, "feat_encoder.in_proj")], 1);
            let h = self.encoder.forward(seq, &self.rope, None).narrow(1, 0, 1);
            let emb = self.proj(&h, "enc_to_lm_proj");
            let next = self.base.forward(emb.copy(), &self.rope, Some(&mut base));
            let q = (self.proj(&next, "fsq_layer.in_proj").tanh() * 9.).round() / 9.;
            let quant = self.proj(&q, "fsq_layer.out_proj");
            let fused = self.proj(&Tensor::cat(&[&quant, &emb], -1), "fusion_concat_proj");
            lm = quant.squeeze_dim(1);
            rh = self
                .residual
                .forward(fused, &self.rope, Some(&mut residual))
                .squeeze_dim(1);
        }
        Ok(ends)
    }
}

#[test]
fn schedules() {
    let s = schedule(16, "cosine125_180");
    assert_eq!(s.len(), 15);
    assert_eq!(s[0].2, 1.25);
    assert_eq!(s[14].2, 1.8);
    assert!((s.iter().map(|x| x.1).sum::<f64>() - s[0].0).abs() < 1e-8);
    assert_eq!(schedule(2, "flat125").len(), 1);
}
