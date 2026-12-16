use std::fmt::Debug;

pub struct RandomVariable {
    name: String,
    data: Vec<f32>, // make more general
}

impl RandomVariable {
    pub fn new(name: &str, data: Vec<f32>) -> RandomVariable {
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
