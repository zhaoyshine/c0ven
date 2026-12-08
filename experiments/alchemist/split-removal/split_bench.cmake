# Experiment: 48 recorded parts against one list polling a host seq. See README.md.
engine_add_kernel_module(split_bench SOURCE experiments/alchemist/split-removal/split_bench.cl
                         OPTIONS -DSPIN=256)
