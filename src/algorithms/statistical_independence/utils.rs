use std::ops::Div;

pub fn vector_rbf(x: &[f32], y: &[f32], squared_bandwidth: f32) -> Vec<f32> {
    let mut res = Vec::default();
    for (a, b) in x.iter().zip(y.iter()) {
        res.push(rbf(*a, *b, squared_bandwidth));
    }
    res
}

pub fn rbf(x: f32, y: f32, squared_bandwidth: f32) -> f32 {
    euclidean_distance(x, y)
        .powi(2)
        .div(-2.0 * squared_bandwidth)
        .exp()
}

pub fn euclidean_distance(x: f32, y: f32) -> f32 {
    (x - y).abs()
}

pub fn median_heuristic(x: &[f32]) -> f32 {
    let n = x.len();
    let mut d: Vec<f32> = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (x[i] - x[j]).powi(2)))
        .collect();

    if d.is_empty() {
        return 1.0;
    }
    d.sort_unstable_by(f32::total_cmp);

    let mid = d.len() / 2;
    let median = if d.len().is_multiple_of(2) {
        (d[mid - 1] + d[mid]) / 2.0
    } else {
        d[mid]
    };

    if median > 0.0 { median } else { 1.0 }
}
