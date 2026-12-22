use std::fmt::Debug;

use rand::{Rng, distr::Distribution};

use crate::models::model_trait::Model;

// todo: (next) add intervention and then recalculate,
// be careful that when adding intervention we don't mess with the original intrinsic data, so that on copy the original data is copied, or just copy the intervened data?
// also be careful because rescaling will hide the intervention because i currently recalculate by shifting the mean and std back to the original
// but once the graph is finished and i do an intervention, i dont want to rescale anymore
// for interventions just add a new vector with the new values, which are then preferred over the rescaled extrinsic data
// todo: (next) maybe instead of only i.i.d. also get Auto-regressive models to generate data?
pub struct RandomVariable {
    name: String,
    intrinsic_data: Vec<f32>,
    intrinsic_mean: f32,
    intrinsic_std_dev: f32,
    extrinsic_data: Vec<f32>,
    is_hidden: bool,
    // takes the intrinsic data, and the data of the parents to generate the output (if parents change this needs to change as well)
    model: Option<Box<dyn Model>>,
}

impl RandomVariable {
    pub fn new_from_distribution<D: Distribution<f32>, R: Rng>(
        name: &str,
        is_hidden: bool,
        distr: D,
        num_samples: usize,
        rng: &mut R,
    ) -> Self {
        let intrinsic_data: Vec<f32> = distr.sample_iter(rng).take(num_samples).collect();
        let (mean, std_dev) = Self::calculate_mean_std_dev(&intrinsic_data);
        RandomVariable {
            name: name.to_string(),
            intrinsic_data: intrinsic_data.clone(),
            extrinsic_data: intrinsic_data,
            intrinsic_mean: mean,
            intrinsic_std_dev: std_dev,
            is_hidden,
            model: None,
        }
    }

    pub fn get_name(&self) -> &str {
        &self.name
    }

    pub fn is_hidden(&self) -> bool {
        self.is_hidden
    }

    /// assumes parents are always provided in the same order
    /// normalizes and rescales the extrinsic data to have the same mean and std_dev as the intrinsic_data
    pub fn update_model_and_recalculate<M: Model>(
        &mut self,
        new_model: M,
        parents: &Vec<Vec<f32>>,
        time_delays_per_parent: &[usize],
    ) {
        self.update_model(new_model);
        self.recalculate(parents, time_delays_per_parent);
    }

    /// assumes parents are always provided in the same order
    /// normalizes and rescales the extrinsic data to have the same mean and std_dev as the intrinsic_data
    pub fn recalculate(&mut self, parents: &Vec<Vec<f32>>, time_delays_per_parent: &[usize]) {
        self.recalculate_extrinsic_data(parents, time_delays_per_parent);
        self.rescale();
    }

    fn rescale(&mut self) {
        let (mean, std_dev) = Self::calculate_mean_std_dev(&self.extrinsic_data);

        let mut normalized_extrinsic = Vec::default();
        let affine_transform = |x: f32| self.intrinsic_std_dev * x + self.intrinsic_mean;
        for x in &self.extrinsic_data {
            let new_val = (x - mean) / std_dev;
            normalized_extrinsic.push(affine_transform(new_val));
        }

        self.extrinsic_data = normalized_extrinsic;
    }

    fn update_model<M: Model>(&mut self, new_model: M) {
        self.model = Some(Box::new(new_model));
    }

    fn recalculate_extrinsic_data(
        &mut self,
        parents: &Vec<Vec<f32>>,
        time_delays_per_parent: &[usize],
    ) {
        assert!(
            self.check_parent_size(parents),
            "parents do not have the same length"
        );

        let new_data = match &self.model {
            Some(m) => {
                // todo should i just add the intrinsic data? if i don't want it, i can always set it to 0 ?
                let mut extrinsic_data = Vec::default();
                for t in 0..self.intrinsic_data.len() {
                    let mut input: Vec<f32> = Vec::default();
                    for (i, p) in parents.iter().enumerate() {
                        let delay = time_delays_per_parent[i];
                        if t >= delay {
                            input.push(p[t - delay]);
                        } else {
                            input.push(0.0);
                        }
                    }
                    input.insert(0, self.intrinsic_data[t]);
                    let res = m.apply(&input);
                    extrinsic_data.push(res);
                }
                extrinsic_data
            }
            None => {
                assert!(
                    parents.is_empty(),
                    "No model is supplied, that means no parents exist, but {} parents values where supplied",
                    parents.len()
                );
                self.intrinsic_data.clone()
            }
        };

        self.extrinsic_data = new_data;
    }

    pub fn get_extrinsic_data(&self) -> &Vec<f32> {
        &self.extrinsic_data
    }

    fn check_parent_size(&self, parents: &Vec<Vec<f32>>) -> bool {
        for p in parents {
            if p.len() != self.intrinsic_data.len() {
                return false;
            }
        }
        true
    }

    pub fn calculate_mean_std_dev(data: &[f32]) -> (f32, f32) {
        let mean: f32 = data.iter().sum::<f32>() / data.len() as f32;
        let var: f32 =
            data.iter().map(|v: &f32| (v - mean).powf(2.0)).sum::<f32>() / data.len() as f32;
        let std_dev: f32 = var.sqrt().max(1e-8);

        (mean, std_dev)
    }

    pub fn to_unknown_node(&self, new_name: &str) -> RandomVariable {
        RandomVariable {
            name: new_name.to_string(),
            intrinsic_data: self.intrinsic_data.clone(),
            intrinsic_mean: self.intrinsic_mean,
            intrinsic_std_dev: self.intrinsic_std_dev,
            extrinsic_data: self.extrinsic_data.clone(),
            is_hidden: self.is_hidden,
            model: None,
        }
    }
}

impl Debug for RandomVariable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "{}", self.name)?;
        match &self.model {
            Some(m) => Debug::fmt(m, f),
            None => f.write_str("none"),
        }
    }
}
