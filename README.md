# Causal Graph Library

This is a library for causal graphs in rust.
It is build on top of [petgraph](https://github.com/petgraph/petgraph).
The focus of this library is to **generate random causal graphs** and provide some algorithms to analyze them.


# Usage
Decide if you want time series data or not by setting number of samples in the config.
- if you want time series data use: num_samples > 1
- if you don't want time series data use : num_samples = 1
- or if you don't want to use observational data in the nodes use: num_samples = 0  (you can then only sample or evaluate at values you are interested in)