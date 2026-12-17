use crate::model::Weights;
use tch::{Kind, Tensor};

fn snake(x: &Tensor, a: &Tensor) -> Tensor {
    let alpha = a.view([1, -1, 1]);
    x + (&alpha * x).sin().square() / (&alpha + 1e-9)
}

#[derive(Default)]
pub struct State(Weights);
impl State {
    fn causal(&mut self, key: &str, x: &Tensor, w: &Tensor, b: &Tensor, dilation: i64) -> Tensor {
        let pad = 6 * dilation;
        let input = match self.0.remove(key) {
            Some(prev) => Tensor::cat(&[&prev, x], 2),
            None => x.constant_pad_nd([pad, 0]),
        };
        self.0.insert(
            key.into(),
            input.narrow(2, input.size()[2] - pad, pad).copy(),
        );
        input.conv1d(&w.transpose(1, 2), Some(b), 1, 0, dilation, w.size()[0])
    }
    pub fn decode(&mut self, w: &Weights, latent: &Tensor) -> anyhow::Result<Vec<f32>> {
        let input = latent.transpose(1, 2).to_kind(Kind::Float);
        let mut x = self.causal("in", &input, &w["in0.w"], &w["in0.b"], 1);
        x = x.conv1d(&w["in1.w"].transpose(1, 2), Some(&w["in1.b"]), 1, 0, 1, 1);
        for (i, stride) in [8, 6, 5, 2, 2, 2].into_iter().enumerate() {
            let block = |name: &str| &w[&format!("b{i}.{name}")];
            x = snake(
                &(x * block("sr_scale").transpose(1, 2) + block("sr_bias").transpose(1, 2)),
                block("up_a"),
            );
            x = x.conv_transpose1d(
                &block("up_w").permute([2, 0, 1]),
                None::<&Tensor>,
                stride,
                0,
                0,
                1,
                1,
            );
            let len = x.size()[2] - stride;
            // Add the previous overlap before applying bias or nonlinearities.
            if let Some(tail) = self
                .0
                .insert(format!("b{i}"), x.narrow(2, len, stride).copy())
            {
                let mut start = x.narrow(2, 0, stride);
                start += tail;
            }
            x = x.narrow(2, 0, len) + block("up_b").view([1, -1, 1]);
            for (j, dil) in [1, 3, 9].into_iter().enumerate() {
                let r = |name: &str| block(&format!("r{j}.{name}"));
                let y = self.causal(
                    &format!("b{i}.r{j}"),
                    &snake(&x, r("a0")),
                    r("w1"),
                    r("b1"),
                    dil,
                );
                x += snake(&y, r("a2")).conv1d(&r("w3").transpose(1, 2), Some(r("b3")), 1, 0, 1, 1);
            }
        }
        let y = self.causal("out", &snake(&x, &w["out.a"]), &w["out.w"], &w["out.b"], 1);
        Ok(Vec::try_from(y.tanh().flatten(0, -1))?)
    }
}
