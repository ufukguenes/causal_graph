# Causal Graph Library

This is a library for causal graphs in rust.
It is build on top of [petgraph](https://github.com/petgraph/petgraph).
The focus of this library is to **generate causal graphs** and provide some algorithms to analyze them.

It works both for time-series and non-time-series data.
The library provides an interface for **observational**, **interventional** and **counterfactual queries**



# Usage
Decide if you want time series data or not by setting number of samples in the config.
- if you want time series data use: num_samples > 1
- if you don't want time series data use : num_samples = 1
- or if you don't want to use observational data in the nodes use: num_samples = 0  (you can then only sample or evaluate at values you are interested in)


```rust
use causal_graph::{
    graph::{
        causal_graph::{CausalGraph, ParentUpdate},
        graph_config::CausalGraphConfig,
        queries::{Interventions, QueryType},
        random_graph::RandomCausalGraph,
    },
    influence::Influence,
    models::{model_trait::RandomModel, polynomial::Polynomial, scaler::ScaledModel},
    random_variables::RandomVariable,
};
use petgraph::graph::NodeIndex;
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::Normal;
use std::collections::HashMap;

let rng = StdRng::seed_from_u64(42);
let number_of_samples = 10;
let warm_up_samples = 100;
let minimum_time_delay = 0;
let maximum_time_delay = 10;

let mut config = CausalGraphConfig::random_config(
    rng,
    number_of_samples,
    minimum_time_delay,
    maximum_time_delay,
    warm_up_samples,
);

let graph = CausalGraph::generate_graph::<_, Polynomial, RandomCausalGraph>(&mut config);

let mut interventions = Interventions::default();
let mut new_values_at_time_step: HashMap<usize, f32> = HashMap::default();
new_values_at_time_step.insert(0, 2.0);
new_values_at_time_step.insert(6, 1.0);
interventions
    .0
    .insert(NodeIndex::new(0), new_values_at_time_step);

let mut query = QueryType::<StdRng>::Counterfactual(interventions);

let result = graph.run_query(&mut query);

println!("{:?}", result);
```

We can also reset the graph to use it for evaluation of causal discovery methods.
This removes the ability to read out the prior knowledge like: which models where used in the Structural Equation Models (SEM), and it removes the hidden confounders from the new graph

```rust
let mut clean_graph = graph.to_only_observable_nodes();
```

You can then add new nodes yourselves.
In this case we add a new root node by sampling the variable from a standard-normal distribution
```rust
let mut rng = StdRng::seed_from_u64(67);
let is_hidden = false;
let distribution = Normal::new(0.0, 1.0).unwrap();
let node = RandomVariable::new_from_distribution(
    "new_variable",
    is_hidden,
    distribution,
    number_of_samples,
    warm_up_samples,
    &mut rng,
);

let new_node_index = clean_graph.add_node(node);
```

And you can also try to predict the relations between existing nodes by updating the edges and their corresponding model in the SEM.

For that we can build a update instance and pass that to the graph, which will then handle recalculating the changes.
Here we choose a randomly generated polynomial which is then shift and scaled to have mean and std_dev of 2.0
```rust
let parent_indices = vec![NodeIndex::new(0), NodeIndex::new(1)];
let edge_weights = vec![Influence::new(0), Influence::new(0)];

let num_parents = 2;
let model = Polynomial::new_random(&mut rng, num_parents);
let new_model = ScaledModel::new(model, 2.0, 2.0);
let update = ParentUpdate {
    parent_indices,
    edge_weights,
    child_index: new_node_index,
    new_model,
};
clean_graph.update_parents(update);
```


Finally we can also export the graph to dot-format for visualization
```rust
let dot_string = clean_graph.to_dot();
std::fs::write("graph.dot", dot_string).unwrap();
```