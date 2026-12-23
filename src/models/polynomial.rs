use std::fmt::Debug;

use crate::models::model_trait::{Model, Scaler};
use rand::RngExt;

struct PolynomialTerm {
    parameter: f32,
    exponents: Vec<f32>,
}

pub struct Polynomial {
    terms: Vec<PolynomialTerm>,
    input_dim: usize,
    scaler: Scaler,
}

impl Polynomial {
    fn assert_dim(&self, x: &[f32]) {
        assert_eq!(
            x.len(),
            self.terms[0].exponents.len(),
            "input dimension of x and parameters do not match x: {}, params: {}",
            x.len(),
            self.terms[0].exponents.len(),
        );
    }
}
// todo for a polynomial like: a * x_0 * x_1 ... where x_0 is intrinsic, the term will always be 0, until for all parents are non 0 (or after rescaling instead of 0 its the mean)
// maybe just add a term: a * x_0^k
impl Model for Polynomial {
    fn new_random<R: RngExt>(rng: &mut R, input_dim: usize) -> Self {
        let num_terms: usize = rng.random_range(2..10);
        let parameters: Vec<f32> = (0..num_terms)
            .map(|_| rng.random_range(-10.0..10.0))
            .collect();

        let mut terms = Vec::default();
        for param in parameters {
            let exponents = (0..input_dim)
                .map(|_| rng.random_range::<i32, _>(1..5) as f32)
                .collect();

            terms.push(PolynomialTerm {
                parameter: param,
                exponents,
            });
        }

        let scaler = Scaler::default();
        Polynomial {
            terms,
            input_dim,
            scaler,
        }
    }

    fn get_input_dim(&self) -> usize {
        self.input_dim
    }

    fn _inner_apply(&self, x: &[f32]) -> f32 {
        self.assert_dim(x);

        let mut result = 0.0;
        for t in &self.terms {
            let mut exp_result = 1.0;
            for (&x_value, &e) in x.iter().zip(t.exponents.iter()) {
                exp_result *= x_value.powf(e);
            }
            result += t.parameter * exp_result;
        }

        result
    }

    fn set_scaler(&mut self, scaler: Scaler) {
        self.scaler = scaler
    }

    fn get_scaler(&self) -> &Scaler {
        &self.scaler
    }
}

impl Debug for Polynomial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Polynomial: ")?;
        for t in &self.terms {
            write!(f, "{:.2}", t.parameter)?;
            for (i, e) in t.exponents.iter().enumerate() {
                write!(f, " x_{}^{:.0}", i, e)?;
            }
            write!(f, " + ")?;
        }

        writeln!(f)?;

        Ok(())
    }
}
