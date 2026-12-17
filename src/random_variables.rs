use std::fmt::Debug;

use rand::{Rng, distr::Distribution};

use crate::models::model_trait::Model;

// todo: add intervention and then recalculate
// todo: we need to keep track of the order of how the parents where provided
// todo: maybe instead of only i.i.d. also get Auto-regressive models to generate data?
pub struct RandomVariable {
    name: String,
    intrinsic_data: Vec<f32>,
    extrinsic_data: Vec<f32>,

    // takes the intrinsic data, and the data of the parents to generate the output (if parents change this needs to change as well)
    model: Option<Box<dyn Model>>,
    // todo: make more general
}

impl RandomVariable {
    pub fn new_from_distribution<D: Distribution<f32>, R: Rng>(
        name: &str,
        distr: D,
        num_samples: usize,
        rng: &mut R,
    ) -> Self {
        let intrinsic_data: Vec<f32> = distr.sample_iter(rng).take(num_samples).collect();
        RandomVariable {
            name: name.to_string(),
            intrinsic_data: intrinsic_data.clone(),
            extrinsic_data: intrinsic_data,
            model: None,
        }
    }

    pub fn get_name(&self) -> &str {
        &self.name
    }

    pub fn update_model_and_recalculate_extrinsic_data<M: Model>(
        &mut self,
        new_model: M,
        parents: &Vec<&Vec<f32>>,
        time_delays_per_parent: &[usize],
    ) {
        self.update_model(new_model);
        self.recalculate_extrinsic_data(parents, time_delays_per_parent);
    }

    fn update_model<M: Model>(&mut self, new_model: M) {
        self.model = Some(Box::new(new_model)); // todo: update always when the parents are also changed, we also need to ensure the order of the parents is always the same wen evaluating
    }

    fn recalculate_extrinsic_data(
        &mut self,
        parents: &Vec<&Vec<f32>>,
        time_delays_per_parent: &[usize],
    ) {
        assert!(
            self.check_parent_size(parents),
            "parents do not have the same length"
        );

        match &self.model {
            Some(m) => {
                // todo should i just add the intrinsic data? if i don't want it, i can always set it to 0 ?
                let mut extrinsic_data = Vec::default();
                for t in 0..self.intrinsic_data.len() {
                    let mut input: Vec<f32> = Vec::default();
                    for (i, p) in parents.iter().enumerate() {
                        if t >= time_delays_per_parent[i] {
                            input.push(0.0);
                        } else {
                            input.push(p[t]);
                        }
                    }
                    input.insert(0, self.intrinsic_data[t]);
                    let res = m.apply(&input);
                    extrinsic_data.push(res);
                }
            }
            None => {
                assert!(
                    parents.is_empty(),
                    "No model is supplied, that means no parents exist, but {} parents values where supplied",
                    parents.len()
                );
                self.extrinsic_data = self.intrinsic_data.clone();
            }
        }
    }

    pub fn get_extrinsic_data(&self) -> &Vec<f32> {
        &self.extrinsic_data
    }

    fn check_parent_size(&self, parents: &Vec<&Vec<f32>>) -> bool {
        for p in parents {
            if p.len() != self.intrinsic_data.len() {
                return false;
            }
        }
        true
    }
}

impl Debug for RandomVariable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name)
    }
}
