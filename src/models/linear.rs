use crate::models::model_trait::{Model, Scaler};
use rand::RngExt;
use std::fmt::Debug;

#[derive(Clone)]
pub struct LinearModel {
    ms: Vec<f32>,
    b: f32,
    input_dim: usize,
    scaler: Scaler,
}

impl Model for LinearModel {
    fn new_random<R: RngExt>(rng: &mut R, input_dim: usize) -> Self {
        let mut ms = Vec::default();
        for _ in 0..input_dim {
            let m = rng.random_range(-10.0..10.0);

            ms.push(m);
        }
        let b = rng.random_range(-10.0..10.0);

        let scaler = Scaler::default();
        LinearModel {
            ms,
            b,
            input_dim,
            scaler,
        }
    }

    fn get_input_dim(&self) -> usize {
        self.input_dim
    }

    fn _inner_apply(&self, x: &[f32]) -> f32 {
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

    fn set_scaler(&mut self, scaler: Scaler) {
        self.scaler = scaler
    }

    fn get_scaler(&self) -> &Scaler {
        &self.scaler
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
