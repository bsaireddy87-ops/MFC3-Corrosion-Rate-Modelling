MFC-3 RANDOMIZED-RUN UPDATE

1. Put run_corrosion_random_each_run.m in a writable folder.
2. Open MATLAB and set Current Folder to that folder.
3. Run:
   run_corrosion_random_each_run
4. A new folder named results_run_YYYYMMDD_HHMMSS is created for each execution.
5. Each run regenerates 500 synthetic rows, corrosion-rate responses, fitted parameters,
   statistics, SVD, Gaussian samples, Markov probabilities, PDE results and 13 PNG graphs.
6. The original model structure and assumed data-generation relationship remain fixed;
   the random input observations and synthetic noise vary between runs.

Important:
- The dataset is synthetic, not actual pipeline inspection data.
- R-squared, RMSE and MAE are in-sample fit metrics, not independent test performance.
- The Markov transition matrix and wall-thickness conversion are illustrative assumptions.
- Do not use this project for industrial pipeline safety decisions.


MATRIX COLOUR UPDATE
- Correlation matrix: custom navy-blue to white to red diverging palette, fixed scale -1 to +1.
- Covariance matrix: custom purple to pale-yellow to green diverging palette, symmetric scale based on the raw covariance values.
- Both matrices show all five variables on both axes and numerical values in every cell.
