use std::fmt::Debug;

use rand::{Rng, distr::Distribution};
use rand_distr::Normal;

use crate::models::model_trait::{Model, Scaler};

// todo: (next) maybe instead of only i.i.d. also get Auto-regressive models to generate data?
// todo: currently i only support normal distribution, because i didnt want to make it generic

/// If the variable is a root node we draw N samples X ~ P_X, where X is the extrinsic data, its always the exogenous data, if its observable depends on if the node is hidden or not
/// If the variable is a child of other nodes we draw noise U_X ~ P_U but the extrinsic data is then a function f(U_X, pa_X) with pa_X the extrinsic data from the parents of X
/// so the child always has non-observable intrinsic data (the exogenous variable) which is never its own node in the graph, but the observable/ endogenous/ extrinsic data is something else
/// we then draw N samples X ~ P(U_X, pa_X) pa_X being the hidden and observable parents
/// as we have SEMs we then calculate the extrinsic values by defining x:= f(P(U_X, pa_X)) and inserting the intrinsic noise and the extrinsic values of the parent
pub struct RandomVariable {
    name: String,
    intrinsic_data: Vec<f32>,
    mean: f32,
    std_dev: f32,
    // only reuse on observational data, do not use for intervention or counterfactual
    extrinsic_data: Vec<f32>,
    is_hidden: bool,
    // takes the intrinsic data, and the data of the parents to generate the output (if parents change this needs to change as well)
    model: Option<Box<dyn Model>>,
    distribution: Normal<f32>,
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
        let intrinsic_data: Vec<f32> = distribution
            .sample_iter(rng)
            .take(num_burn_in_samples + num_samples)
            .collect();

        let (mean, std_dev) = Scaler::calculate_mean_std_dev(&intrinsic_data);

        RandomVariable {
            name: name.to_string(),
            intrinsic_data: intrinsic_data.clone(),
            mean,
            std_dev,
            extrinsic_data: intrinsic_data,
            is_hidden,
            model: None,
            distribution,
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
    pub fn update_model_and_recalculate<M: Model>(
        &mut self,
        new_model: M,
        parents_extrinsic_and_burn_in: &[Vec<f32>],
        time_delays_per_parent: &[usize],
    ) {
        assert!(
            self.check_parent_size(parents_extrinsic_and_burn_in),
            "parents do not have the same extrinsic length"
        );

        self.model = Some(Box::new(new_model));
        self.extrinsic_data = self.calculate_extrinsic_data(
            parents_extrinsic_and_burn_in,
            time_delays_per_parent,
            None,
        );

        let new_scaler = Scaler::new_from_data(&self.extrinsic_data, self.mean, self.std_dev);

        // todo: when using auto regressive i need to recalculate extrinsics again completely after setting the scaler
        for x in &mut self.extrinsic_data {
            *x = new_scaler.scale(*x);
        }
        self.model.as_mut().unwrap().set_scaler(new_scaler);
    }

    /// assumes parents are always provided in the same order
    /// this needs the parents with the proper time delay
    pub fn sample<R: Rng>(&self, parents: &[f32], rng: &mut R) -> f32
    where
        Self: Sized,
    {
        let intrinsic_sample = self.sample_from_intrinsic(1, rng)[0];
        self.evaluate(intrinsic_sample, parents)
    }

    pub fn sample_from_intrinsic<R: Rng>(&self, num_samples: usize, rng: &mut R) -> Vec<f32> {
        self.distribution
            .sample_iter(rng)
            .take(num_samples)
            .collect()
    }

    pub fn evaluate(&self, intrinsic_sample: f32, parents: &[f32]) -> f32 {
        match &self.model {
            Some(m) => {
                let mut input = vec![intrinsic_sample];
                input.extend_from_slice(parents);
                m.apply(&input)
            }
            None => intrinsic_sample,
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
        alternative_intrinsics: Option<&[f32]>,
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

            let intrinsic = match alternative_intrinsics {
                Some(alt) => alt[t],
                None => self.intrinsic_data[t],
            };

            let res = self.evaluate(intrinsic, &input);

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
    /// todo: maybe i dont want to share the intrinsic data and distribution, if i use sample_from_intrinsic for the intervention, its easy to uncover the hidden part
    pub fn to_unknown_node(&self, new_name: &str) -> RandomVariable {
        RandomVariable {
            name: new_name.to_string(),
            intrinsic_data: self.intrinsic_data.clone(),
            mean: self.mean,
            std_dev: self.std_dev,
            extrinsic_data: self.extrinsic_data.clone(),
            is_hidden: self.is_hidden,
            model: None,
            distribution: self.distribution,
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
            None => f.write_str("none"),
        }
    }
}
