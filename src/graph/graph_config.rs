use rand::Rng;

pub struct CausalGraphConfig<R: Rng> {
    pub number_of_initial_nodes: usize,
    pub number_of_combined_nodes: usize,
    pub number_of_hidden_confounders: usize,
    pub max_number_of_parents: usize,
    pub time_steps: usize, // todo we dont necessarily want time steps/ time series data
    pub min_time_delay: usize,
    pub max_time_delay: usize, // todo use these
    pub rng: R,
}
