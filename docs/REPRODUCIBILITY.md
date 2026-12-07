# Reproduction notes

## Lightweight preview

Run python examples/inspect_training_data.py. The default file is resolved relative to the script; custom relative paths are relative to the working directory.

The JSON reports the input SHA-256, row count, columns and numeric ranges. It rejects missing/non-finite values, non-positive time or viscosity, and decreasing time. This checks the input representation, not instrument accuracy or model validity.

## Historical training

Imports include NumPy, pandas, SciPy, Matplotlib, seaborn, TensorFlow and DeepXDE. The supporting XLSX files need an Excel reader such as openpyxl. The original package versions and hardware configuration were not committed.

CO2V10inverse.py uses TensorFlow-specific Bessel functions, trainable parameters and a logarithmic output transform. Comments listing multiple DeepXDE backends do not establish portability of this implementation. Check API compatibility and numerical behavior before a long run.

1. Work from the repository root: relative paths refer to SolubilityPS.xlsx, CombinedDataPS_p2.xlsx and TrainingData.
2. Verify the selected experiment's units and inspect its CSV.
3. Create variableTrained/ for the parameter callback. Use separate output locations for new experiments.
4. Start with one short condition. runFile.py launches five conditions with substantial iteration counts.
5. Record the backend, package versions, seed, geometry, loss weights, input hashes and output locations.

## Interpreting saved results

Keep training loss, response-fit error and transport-parameter validation separate. Saved plots do not have complete machine-readable run manifests.

The literature-labeled series in figures/DConstantVsLit.png have no complete bibliographic identifiers recorded beside the plot. Recover the original references before reusing that comparison in a publication.

The documentation/data-preview changes do not claim a new scientific result.
