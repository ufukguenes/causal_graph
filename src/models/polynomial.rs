use std::fmt::Debug;

use crate::models::model_trait::{Model, RandomModel};
use rand::{RngExt, seq::SliceRandom};

#[derive(Debug, Clone)]
struct PolynomialTerm {
    parameter: f32,
    exponents: Vec<i32>,
}

#[derive(Clone)]
pub struct Polynomial {
    terms: Vec<PolynomialTerm>,
    input_dim: usize,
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

    /// sample exponents ensuring each input dimension gets at least one exponent > 0
    fn sample_exponents<R: RngExt>(
        rng: &mut R,
        num_terms: usize,
        input_dim: usize,
        num_active_inputs_per_term: usize,
    ) -> Vec<Vec<i32>> {
        let mut input_dims: Vec<usize> = (0..input_dim).collect();
        input_dims.shuffle(rng);

        let mut exponents: Vec<Vec<i32>> = input_dims
            .chunks(num_active_inputs_per_term)
            .map(|active| {
                let mut exponents_per_term = vec![0; input_dim];
                for &idx in active {
                    exponents_per_term[idx] = rng.random_range(1..5);
                }
                exponents_per_term
            })
            .collect();

        while exponents.len() < num_terms {
            let mut exponents_per_term = vec![0; input_dim];
            for idx in rand::seq::index::sample(rng, input_dim, num_active_inputs_per_term) {
                exponents_per_term[idx] = rng.random_range(1..5);
            }
            exponents.push(exponents_per_term);
        }

        exponents
    }
}

impl Model for Polynomial {
    fn get_input_dim(&self) -> usize {
        self.input_dim
    }

    fn apply(&self, x: &[f32]) -> f32 {
        self.assert_dim(x);

        let mut result = 0.0;
        for t in &self.terms {
            let mut exp_result = 1.0;
            for (&x_value, &e) in x.iter().zip(t.exponents.iter()) {
                exp_result *= x_value.powi(e);
            }
            result += t.parameter * exp_result;
        }

        result
    }
}

impl RandomModel for Polynomial {
    fn new_random<R: RngExt>(rng: &mut R, input_dim: usize) -> Self {
        let min_range = input_dim.min(2);
        let max_range = input_dim.min(5);
        let num_active_inputs_per_term = if min_range == max_range {
            min_range
        } else {
            rng.random_range(min_range..max_range)
        };

        let additional_terms = rng.random_range(1..3);
        let num_terms = input_dim / num_active_inputs_per_term + additional_terms;

        let parameters: Vec<f32> = (0..num_terms)
            .map(|_| {
                let sign = rng.random_range::<f32, _>(-1.0..1.0).signum();
                let val = rng.random_range(0.5..10.0);
                sign * val
            })
            .collect();

        let mut terms = Vec::default();
        let mut exponents =
            Self::sample_exponents(rng, num_terms, input_dim, num_active_inputs_per_term);
        for param in parameters.iter() {
            terms.push(PolynomialTerm {
                parameter: *param,
                exponents: exponents.pop().unwrap(),
            });
        }

        Polynomial { terms, input_dim }
    }
}

impl Debug for Polynomial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Polynomial: ")?;
        for t in &self.terms {
            write!(f, "{:.2}", t.parameter)?;
            for (i, e) in t.exponents.iter().enumerate() {
                if *e > 0 {
                    write!(f, " x_{}^{:.0}", i, e)?;
                }
            }
            write!(f, " + ")?;
        }

        writeln!(f)?;

        Ok(())
    }
}
