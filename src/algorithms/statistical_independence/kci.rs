use std::ops::Mul;

use crate::algorithms::statistical_independence::utils::{
    median_heuristic, rbf, squared_distance, stack,
};
use faer::linalg::solvers::DenseSolveCore;
use faer::{Mat, MatRef, Row, Scale, Side};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::num_traits::Pow;
use rand_distr::{ChiSquared, Distribution};
use statrs::distribution::{ContinuousCDF, Gamma};

pub enum DistributionType {
    Asymptotical { sample_size: usize },
    Approximate,
}

pub fn unconditional_kernel_conditional_independence(
    x: &[f32],
    y: &[f32],
    distribution_type: DistributionType,
    filter_small_eigenvalues: bool,
) -> (f32, f32) {
    let n = x.len();
    let h = get_subtraction_matrix(n);

    let x_mat = Mat::from_fn(x.len(), 1, |i, _| x[i]);
    let y_mat = Mat::from_fn(y.len(), 1, |i, _| y[i]);

    let k_x = centered_kernel_matrix(&x_mat, &h);
    let k_y = centered_kernel_matrix(&y_mat, &h);

    // todo instead of calculating the full k_xy i can only calculate the values i need for the trace
    let k_xy = &k_x * &k_y;
    let trace_k_xy = get_trace(&k_xy);

    let t_ui = (1.0 / n as f32) * trace_k_xy;

    let p_value = match distribution_type {
        DistributionType::Asymptotical { sample_size } => unconditional_asymptotical_distribution(
            t_ui,
            k_x,
            k_y,
            filter_small_eigenvalues,
            sample_size,
        ),
        DistributionType::Approximate => {
            let n_2 = n.pow(2) as f32;
            let n_4 = n.pow(4) as f32;
            let expected_asymp_tui = (1.0 / n_2) * get_trace(&k_x) * get_trace(&k_y);
            // todo instead of calculating the full k_xy i can only calculate the values i need for the trace
            let variance_asymp_tui =
                (2.0 / n_4) * get_trace(&(&k_x * &k_x)) * get_trace(&(&k_y * &k_y));
            approximate_distribution(t_ui, expected_asymp_tui, variance_asymp_tui)
        }
    };

    (t_ui, p_value)
}

pub fn kernel_conditional_independence(
    x: &[f32],
    y: &[f32],
    z: &[&[f32]],
    distribution_type: DistributionType,
    filter_small_eigenvalues: bool,
) -> (f32, f32) {
    let n = x.len();
    let h = get_subtraction_matrix(n);

    let x_mat = Mat::from_fn(n, 1, |i, _| x[i]);
    let y_mat = Mat::from_fn(n, 1, |i, _| y[i]);
    let z_mat = Mat::from_fn(n, z.len(), |i, j| z[j][i]);

    let k_y = centered_kernel_matrix(&y_mat, &h);
    let k_z = centered_kernel_matrix(&z_mat, &h);
    let k_x_dots = centered_kernel_matrix(&stack(&x_mat, &z_mat), &h);

    let r_z = get_r_matrix(k_z, Scale(1e-3));
    let k_y_given_z = &r_z * k_y * &r_z;
    let k_x_dots_given_z = &r_z * k_x_dots * &r_z;

    let ww = get_ww(&k_x_dots_given_z, &k_y_given_z);

    // todo instead of calculating the full k_xy i can only calculate the values i need for the trace
    let k_xy = k_x_dots_given_z * k_y_given_z;
    let trace_k_xy = get_trace(&k_xy);

    let t_ci = (1.0 / n as f32) * trace_k_xy;

    let p_value = match distribution_type {
        DistributionType::Asymptotical { sample_size } => {
            conditional_asymptotic_distribution(t_ci, &ww, n, filter_small_eigenvalues, sample_size)
        }
        DistributionType::Approximate => {
            let n_2 = n.pow(2) as f32;
            // todo instead of calculating the full k_xy i can only calculate the values i need for the trace

            let expected_asymp_tci = (1.0 / n as f32) * get_trace(&ww);
            let variance_asymp_tci = (2.0 / n_2) * get_trace(&(&ww * &ww));
            approximate_distribution(t_ci, expected_asymp_tci, variance_asymp_tci)
        }
    };

    (t_ci, p_value)
}

pub fn get_ww(k_xz: &Mat<f32>, k_yz: &Mat<f32>) -> Mat<f32> {
    let n = k_xz.shape().0;
    Mat::from_fn(n, n, |i, j| k_xz[(i, j)] * k_yz[(i, j)])
}

pub fn centered_kernel_matrix(x: &Mat<f32>, h: &Mat<f32>) -> Mat<f32> {
    let n = x.nrows();
    let x_bandwidth = median_heuristic(x).powi(2);
    let k = Mat::from_fn(n, n, |i, j| rbf(squared_distance(x, i, j), x_bandwidth));

    h * k * h
}

pub fn get_subtraction_matrix(n: usize) -> Mat<f32> {
    let subtract = Mat::full(n, n, 1.0 / n as f32);
    Mat::<f32, _, _>::identity(n, n) - subtract
}

pub fn filter_eigenvalues(ev: &[f32]) -> Vec<f32> {
    let max = ev.iter().max_by(|a, b| f32::total_cmp(a, b)).unwrap();
    ev.iter().cloned().filter(|&v| v > max * 1e-5).collect()
}

pub fn get_trace(mat: &Mat<f32>) -> f32 {
    mat.diagonal().column_vector().sum()
}

pub fn get_r_matrix(centralized_kernel: Mat<f32>, epsilon: Scale<f32>) -> Mat<f32> {
    let n = centralized_kernel.shape().0;
    let mat = centralized_kernel + epsilon * Mat::<f32>::identity(n, n);
    epsilon * mat.llt(Side::Lower).unwrap().inverse()
}

pub fn unconditional_asymptotical_distribution(
    t_ui: f32,
    k_x: Mat<f32>,
    k_y: Mat<f32>,
    filter_small_eigenvalues: bool,
    sample_size: usize,
) -> f32 {
    let n = k_x.shape().0;
    let mut ev_kx = k_x.self_adjoint_eigenvalues(Side::Lower).unwrap();
    let mut ev_ky = k_y.self_adjoint_eigenvalues(Side::Lower).unwrap();

    if filter_small_eigenvalues {
        ev_kx = filter_eigenvalues(&ev_kx);
        ev_ky = filter_eigenvalues(&ev_ky);
    }

    let n_squared = n.pow(2) as f32;
    let weights_iter = ev_kx
        .iter()
        .flat_map(|&a| ev_ky.iter().map(move |b| a * b / n_squared));

    sample_p_value(t_ui, weights_iter, sample_size)
}

pub fn conditional_asymptotic_distribution(
    t_ci: f32,
    ww: &Mat<f32>,
    n: usize,
    filter_small_eigenvalues: bool,
    sample_size: usize,
) -> f32 {
    let mut ev = ww.self_adjoint_eigenvalues(Side::Lower).unwrap();

    if filter_small_eigenvalues {
        ev = filter_eigenvalues(&ev);
    }

    let weights_iter = ev.iter().map(|&a| (1.0 / n as f32) * a);

    sample_p_value(t_ci, weights_iter, sample_size)
}

pub fn sample_p_value(
    threshold: f32,
    weights_iter: impl Iterator<Item = f32>,
    sample_size: usize,
) -> f32 {
    let rng = StdRng::seed_from_u64(42);
    let mut chi_2_iter = ChiSquared::new(1.0).unwrap().sample_iter(rng);
    let mut samples_iter = weights_iter.map(|w| w * chi_2_iter.next().unwrap());

    let mut exceed_null_sample = 0;

    for _ in 0..sample_size {
        let null_sample: f32 = samples_iter.next().unwrap();
        if null_sample >= threshold {
            exceed_null_sample += 1;
        }
    }

    (exceed_null_sample + 1) as f32 / (sample_size + 1) as f32
}

pub fn approximate_distribution(
    x: f32,
    expected_value_of_the_asymptotical_distr: f32,
    variance_of_the_asymptotical_distr: f32,
) -> f32 {
    let k = expected_value_of_the_asymptotical_distr.pow(2) / variance_of_the_asymptotical_distr;
    let theta = variance_of_the_asymptotical_distr / expected_value_of_the_asymptotical_distr;

    let distr = Gamma::new(k as f64, theta as f64).unwrap();

    distr.sf(x as f64) as f32
}
