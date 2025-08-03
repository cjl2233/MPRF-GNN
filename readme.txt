Project Description: Multi-Parameter Radiomics Feature Graph Neural Network
Innovation: Using three discretization parameters with fixed bin sizes of 32, 64, and 128, and 23 filters, the project constructs a graph structure using feature vectors extracted from the tumor region under each parameter as vertices. Four fusion methods (input fusion, feature fusion, graph fusion, and decision fusion) are employed for multimodal fusion.



Environment:
Python 3.10.16
pytorch 2.5.1
pytorch_cuda 11.8
pytorch_geometric 2.6.1

Environment Details: environment.yml
Environment Installation Code: conda env create -f /path/to/destination/environment.yml
Activate the environment: conda activate your_env_name



File Description:
HNC_data: Graph Structure Construction

ex_basic: Single-modal Experiment
ex_combined_congraph: Graph Fusion Experiment
ex_combined_incat: Input Fusion
ex_combined_outcat: Decision-side Fusion
ex_combined_veccat: Feature Fusion

model_GCN_veccat: Feature Fusion Graph Network
model_GCN_congraph: Graph Fusion Graph Network

results_tv_div.pkl: Coordinate Set for the Training-Validation Split of the Training Set Using 20-fold 5-fold Cross-Validation