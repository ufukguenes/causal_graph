use crate::models::model_trait::{Model, RandomModel};
use rand::RngExt;
use std::fmt::Debug;

#[derive(Clone)]
pub struct LinearModel {
    ms: Vec<f32>,
    b: f32,
    input_dim: usize,
}

impl Model for LinearModel {
    fn get_input_dim(&self) -> usize {
        self.input_dim
    }

    fn apply(&self, x: &[f32]) -> f32 {
        let mut result = 0.0;

        assert_eq!(
            x.len(),
            self.ms.len(),
            "input dimension of x and parameters do not match x: {}, params: {}",
            x.len(),
            self.ms.len()
        );

        for (&x_val, &m) in x.iter().zip(self.ms.iter()) {
            result += m * x_val
        }

        result + self.b
    }
}

impl RandomModel for LinearModel {
    fn new_random<R: RngExt>(rng: &mut R, input_dim: usize) -> Self
    where
        Self: Sized,
    {
        let mut ms = Vec::default();
        for _ in 0..input_dim {
            let m = rng.random_range(-10.0..10.0);

            ms.push(m);
        }
        let b = rng.random_range(-10.0..10.0);

        LinearModel { ms, b, input_dim }
    }
}

impl Debug for LinearModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Linear:")?;
        for (i, m) in self.ms.iter().enumerate() {
            write!(f, " {:.2} x_{} +", m, i)?;
        }

        writeln!(f, " {:.2}", self.b)?;

        Ok(())
    }
}
