# Experiment: router_group's 10 KB jobs->x store, its W=1 and W=16 work-group widths. See README.md.
engine_add_kernel_module(pcie_store SOURCE experiments/alchemist/router-group-pcie/pcie_store.cl
                         OPTIONS -DGROUP_WG=128 -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
engine_add_kernel_module(pcie_store_w16 SOURCE experiments/alchemist/router-group-pcie/pcie_store.cl
                         OPTIONS -DGROUP_WG=256 -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
