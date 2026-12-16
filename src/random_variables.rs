use std::fmt::Debug;

use rand::{Rng, distr::Distribution};

// todo: also add the model the variable, so that we can recalculate for interventions, and get the gradient,
// then we also need to keep the actual parents in the node, or make them accessible, and not calculate all values at the beginning but lazy
// todo: maybe instead of only i.i.d. also get Auto-regressive models to generate data?
pub struct RandomVariable {
    name: String,
    data: Vec<f32>,
    // todo: make more general
    // todo add intrinsic data, which is the only part that can later be acted on/ changed/ intervened
}

impl RandomVariable {
    pub fn new_from_data<D: Distribution<f32>, R: Rng>(
        name: &str,
        data: Vec<f32>,
        noise_distribution: D,
        rng: &mut R,
    ) -> Self {
        let noise = noise_distribution.sample_iter(rng);

        let mut noise_data = Vec::default();

        for (value, noise) in data.iter().zip(noise) {
            noise_data.push(value + noise);
        }

        RandomVariable {
            name: name.to_string(),
            data,
        }
    }

    pub fn new_from_distribution<D: Distribution<f32>, R: Rng>(
        name: &str,
        distr: D,
        num_samples: usize,
        rng: &mut R,
    ) -> Self {
        let data = distr.sample_iter(rng).take(num_samples).collect();
        RandomVariable {
            name: name.to_string(),
            data,
        }
    }

    pub fn get_name(&self) -> &str {
        &self.name
    }

    pub fn get_data(&self) -> &Vec<f32> {
        &self.data
    }

    pub fn calculate_mean_std_dev(&self) -> (f32, f32) {
        let mean: f32 = self.data.iter().sum::<f32>() / self.data.len() as f32;
        let var: f32 = self
            .data
            .iter()
            .map(|v: &f32| (v - mean).powf(2.0))
            .sum::<f32>()
            / self.data.len() as f32;
        let std_dev: f32 = var.sqrt().max(1e-8);

        (mean, std_dev)
    }
}

impl Debug for RandomVariable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name)
    }
}
