use rand::Rng;

pub struct CausalGraphConfig<R: Rng> {
    pub number_of_initial_nodes: usize,
    pub number_of_combined_nodes: usize,
    pub number_of_hidden_confounders: usize,
    pub max_number_of_parents: usize,
    pub time_steps: usize, // todo we dont necessarily want time steps/ time series data
    pub min_time_delay: usize,
    pub max_time_delay: usize,
    pub rng: R,
}

impl<R: Rng> CausalGraphConfig<R> {
    pub fn validate(&self) -> Result<(), String> {
        if self.min_time_delay >= self.time_steps
            || self.max_time_delay >= self.time_steps
            || self.min_time_delay > self.max_time_delay
        {
            Err(format!(
                "minimum or maximum time delay to large for selected time_steps: {}, min_time_delay: {}, max_time_delay {}",
                self.time_steps, self.min_time_delay, self.max_time_delay,
            ))
        } else {
            Ok(())
        }
    }
}
