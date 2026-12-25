use std::ops::Div;

pub fn vector_rbf(x: &[f32], y: &[f32], bandwidth: f32) -> Vec<f32> {
    let mut res = Vec::default();
    for (a, b) in x.iter().zip(y.iter()) {
        res.push(rbf(*a, *b, bandwidth));
    }
    res
}

pub fn rbf(x: f32, y: f32, bandwidth: f32) -> f32 {
    euclidean_distance(x, y).powi(2).div(-2.0 * bandwidth).exp()
}

pub fn euclidean_distance(x: f32, y: f32) -> f32 {
    (x - y).abs()
}

pub fn median_heuristic(x: &[f32], y: &[f32]) -> f32 {
    let mut res = Vec::default();
    for (a, b) in x.iter().zip(y.iter()) {
        res.push(euclidean_distance(*a, *b).powi(2));
    }

    res.sort_unstable_by(|x, y| x.partial_cmp(y).unwrap());

    let middle = res.len() / 2;
    let median = if res.len() % 2 == 0 {
        (res[middle - 1] + res[middle]) / 2.0
    } else {
        res[middle]
    };

    median.sqrt()
}
