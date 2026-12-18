# **S**imultaneous re**C**onstruction **A**nd **M**apping

![Numerical](https://img.shields.io/badge/Numerical-BE185D?style=flat-square) ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) ![PyElastica](https://img.shields.io/badge/PyElastica-475569?style=flat-square)

**Related rod modeling** [`numeric-elastica`](../numeric-elastica/README.md)

This repository implements methods for detecting external contact applied to a Cosserat rod, built within [PyElastica](https://github.com/GazzolaLab/PyElastica) syntax. The goal is to predict contact labels (contact/no-contact) at each element dynamically.

The project explores a range of approaches from simple physics-based baselines (threshold detection on strain/curvature, model-based residual detection) to classical supervised learning methods (per-segment classifiers) and more advanced sequence models (CNNs, LSTMs, Transformers) that capture spatial and temporal structure in contact patterns.

## Data structure

Following data structure convention is used:

### Simulation

The `SimulationData` dataclass represents the core per-file structure for Cosserat rod simulation data. Each instance contains arrays describing the state of the rod over all simulation time frames. Key fields include:

> TODO: This may need adjustment for multi-rod multi-object simulation.

> Note: Use pyelstica data convension -- n_nodes-1 == n_elements == n_voronoi+1

- position: (T, 3, n_nodes)  
- director: (T, 3, n_elements)  
- kappa: (T, 3, n_voronoi)  
- sigma: (T, 3, n_elements)  
- rest_kappa: (T, 3, n_voronoi)  
- rest_sigma: (T, 3, n_elements)  
- velocity_collection: (T, 3, n_nodes)
- omega_collection: (T, 3, n_elements)
- contact_positions: (T, n_elements)  
- contact_forces: (T, n_elements)  

File must be pickle-loadable.
