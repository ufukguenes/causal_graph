use rand::{Rng, RngExt};

pub struct CausalGraphConfig<R: Rng> {
    pub number_of_initial_nodes: usize,
    pub number_of_combined_nodes: usize,
    pub number_of_hidden_confounders: usize,
    pub max_number_of_parents: usize,
    pub time_steps: usize,
    pub min_time_delay: usize,
    pub max_time_delay: usize,
    pub number_of_burn_in_samples: usize,
    pub rng: R,
}

impl<R: Rng> CausalGraphConfig<R> {
    pub fn validate(&self) -> Result<(), String> {
        if self.min_time_delay > self.time_steps
            || self.max_time_delay > self.time_steps
            || self.min_time_delay > self.max_time_delay
            || self.number_of_burn_in_samples >= self.max_time_delay
        {
            Err(format!(
                "minimum or maximum time delay to large for selected time_steps: {}, min_time_delay: {}, max_time_delay {}, those should always be less or equal to the number of num_burn_in_samples {}",
                self.time_steps,
                self.min_time_delay,
                self.max_time_delay,
                self.number_of_burn_in_samples
            ))
        } else {
            Ok(())
        }
    }

    pub fn random_config<Re: RngExt>(
        rng_ext: &mut Re,
        rng: R,
        time_steps: usize,
        min_time_delay: usize,
        max_time_delay: usize,
        number_of_burn_in_samples: usize,
    ) -> Self {
        let number_of_initial_nodes = rng_ext.random_range(1..50);
        let number_of_combined_nodes = rng_ext.random_range(1..50);
        let number_of_hidden_confounders = rng_ext.random_range(1..50);
        let max_number_of_parents = rng_ext.random_range(1..50);

        CausalGraphConfig {
            number_of_initial_nodes,
            number_of_combined_nodes,
            number_of_hidden_confounders,
            max_number_of_parents,
            time_steps,
            min_time_delay,
            max_time_delay,
            rng,
            number_of_burn_in_samples,
        }
    }
}
