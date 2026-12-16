use std::fmt::Debug;

use rand::{Rng, distr::Distribution};

pub struct RandomVariable {
    name: String,
    data: Vec<f32>,
    // make more general
    //todo add an intrinsical data, which is used together with the parents to calculate the output (use time delay for parents)
}

impl RandomVariable {
    pub fn new_from_data(name: &str, data: Vec<f32>) -> Self {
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
}

impl Debug for RandomVariable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name)
    }
}
