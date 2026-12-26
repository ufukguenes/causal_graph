use std::fmt::Debug;

use rand::{Rng, distr::Distribution};
use rand_distr::Normal;

use crate::models::{model_trait::Model, scaler::ScaledModel};

// todo: (next) maybe instead of only i.i.d. also get Auto-regressive models to generate data?
// todo: currently i only support normal distribution, because i didnt want to make it generic

/// If the variable is a root node we draw N extrinsic values from X ~ P_X, where X is the extrinsic data, its always the exogenous data, if its observable depends on if the node is hidden or not
/// If the variable is a child of other nodes the extrinsic values are defined from the SEM with x := f(pa_X) with pa_X the extrinsic data from the parents of X, if you want it to have its own noise, make sure to add a new root node as parent.

#[derive(Clone)]
pub struct RandomVariable {
    name: String,
    // only reuse on observational data, do not use for intervention or counterfactual
    extrinsic_data: Vec<f32>,
    is_hidden: bool,
    // takes the intrinsic data, and the data of the parents to generate the output (if parents change this needs to change as well)
    model: Option<ScaledModel>,
    distribution: Option<Normal<f32>>,
    num_samples: usize,
    num_burn_in_samples: usize,
}

impl RandomVariable {
    pub fn new_from_distribution<R: Rng>(
        name: &str,
        is_hidden: bool,
        distribution: Normal<f32>,
        num_samples: usize,
        num_burn_in_samples: usize,
        rng: &mut R,
    ) -> Self {
        let extrinsic_data: Vec<f32> = distribution
            .sample_iter(rng)
            .take(num_burn_in_samples + num_samples)
            .collect();

        RandomVariable {
            name: name.to_string(),
            extrinsic_data,
            is_hidden,
            model: None,
            distribution: Some(distribution),
            num_samples,
            num_burn_in_samples,
        }
    }

    pub fn new_with_future_model(
        name: &str,
        is_hidden: bool,
        num_samples: usize,
        num_burn_in_samples: usize,
    ) -> Self {
        RandomVariable {
            name: name.to_string(),
            extrinsic_data: Vec::default(),
            is_hidden,
            model: None,
            distribution: None,
            num_samples,
            num_burn_in_samples,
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
    /// and updates the models scaler to match
    pub fn update_model_and_recalculate(
        &mut self,
        new_model: ScaledModel,
        parents_extrinsic_and_burn_in: &[Vec<f32>],
        time_delays_per_parent: &[usize],
    ) {
        assert!(
            self.check_parent_size(parents_extrinsic_and_burn_in),
            "parents do not have the same extrinsic length"
        );

        self.model = Some(new_model);

        self.extrinsic_data =
            self.calculate_extrinsic_data(parents_extrinsic_and_burn_in, time_delays_per_parent);
        self.model
            .as_mut()
            .unwrap()
            .init_normalizing(&self.extrinsic_data);

        // todo: when using auto regressive i need to recalculate extrinsics again completely after setting the scaler
        for x in &mut self.extrinsic_data {
            *x = self.model.as_ref().unwrap().scale(*x);
        }
    }

    pub fn sample_from_distribution<R: Rng>(
        &self,
        num_samples: usize,
        rng: &mut R,
    ) -> Result<Vec<f32>, String> {
        match self.distribution {
            Some(d) => Ok(d.sample_iter(rng).take(num_samples).collect()),
            None => Err("No distribution has been set".to_string()),
        }
    }

    pub fn evaluate(&self, parents: &[f32]) -> Result<f32, String> {
        // todo this needs time step
        match &self.model {
            Some(m) => Ok(m.apply(parents)),
            None => Err("No model has been set ".to_string()),
        }
    }

    /// assumes parents are always provided in the same order
    /// because we use at least the same amount of burn in values (guaranteed in the config) as the maximum delay
    /// at the beginning of the first extrinsic value, this will have correct data.
    /// this calculates the burn in samples without a time delay, until a parent gets to its time delay value
    /// this is better than waiting until all parents delay is over because it allows the re-scaling to have more sensible data to work with
    pub fn calculate_extrinsic_data(
        &self,
        parents_extrinsic: &[Vec<f32>],
        time_delays_per_parent: &[usize],
    ) -> Vec<f32> {
        // todo should i just add the intrinsic data? if i don't want it, i can always set it to 0 ?

        // todo is it correct that when i use this for interventions, i dont use the intervened value if the delay is not yet passed
        let mut extrinsic_data: Vec<f32> = Vec::default();
        for t in 0..self.total_samples() {
            let mut input: Vec<f32> = Vec::default();
            for (i, p) in parents_extrinsic.iter().enumerate() {
                let delay = time_delays_per_parent[i];
                if t >= delay {
                    input.push(p[t - delay]);
                } else {
                    input.push(p[t]);
                }
            }

            let res = self.evaluate(&input).unwrap();

            extrinsic_data.push(res);
        }
        extrinsic_data
    }

    pub fn get_extrinsic_data(&self) -> &[f32] {
        &self.extrinsic_data[self.num_burn_in_samples..]
    }

    pub(crate) fn get_burn_in_and_extrinsic_data(&self) -> &[f32] {
        &self.extrinsic_data
    }

    fn check_parent_size(&self, parents: &[Vec<f32>]) -> bool {
        for p in parents {
            if p.len() != self.total_samples() {
                return false;
            }
        }
        true
    }

    pub fn total_samples(&self) -> usize {
        self.num_burn_in_samples + self.num_samples
    }

    pub fn number_of_burn_in_samples(&self) -> usize {
        self.num_burn_in_samples
    }

    /// this sets the model to None
    pub fn to_unknown_node(&self, new_name: &str) -> RandomVariable {
        RandomVariable {
            name: new_name.to_string(),
            extrinsic_data: self.extrinsic_data.clone(),
            is_hidden: self.is_hidden,
            model: None,
            distribution: None,
            num_samples: self.num_samples,
            num_burn_in_samples: self.num_burn_in_samples,
        }
    }
}

impl Debug for RandomVariable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "{}", self.name)?;
        match &self.model {
            Some(m) => Debug::fmt(m, f),
            None => match self.distribution {
                Some(d) => writeln!(
                    f,
                    "distribution mean {:.2}, std_dev {:.2}",
                    d.mean(),
                    d.std_dev()
                ),
                None => f.write_str("unknown"),
            },
        }
    }
}
