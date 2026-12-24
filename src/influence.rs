use std::fmt::Debug;

#[derive(Clone)]
pub struct Influence {
    time_step_delay: usize,
}

impl Influence {
    pub fn new(time_step_delay: usize) -> Self {
        Influence { time_step_delay }
    }
    pub fn get_time_step_delay(&self) -> usize {
        self.time_step_delay
    }
}

impl Debug for Influence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.time_step_delay)
    }
}
