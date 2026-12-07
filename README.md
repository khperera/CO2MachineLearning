# CO₂ diffusion inferred from rheological measurements

Research software for estimating CO₂ transport in polymers from time-dependent rheological measurements. The workflow combines constitutive fitting, a radial diffusion solution and a physics-informed neural network to connect changing concentration with the measured torque response.

The inverse problem is the central idea: estimate a transport parameter from a mechanical response rather than a direct concentration measurement.

<img src="figures/DConstantVsLit.png" width="720" alt="Historical comparison of diffusion coefficients versus temperature, with experimental and literature-labeled series">

*Existing research output comparing diffusion coefficients across temperatures. The comparison series are labeled Sato and Wang in the original figure; this is not a newly reproduced benchmark.*

## Try the included data

Python 3.10+ is enough for this preview. No TensorFlow, GPU or download is required.

~~~sh
python examples/inspect_training_data.py
python examples/inspect_training_data.py --input TrainingData/80-130.csv --output demo-output/data-summary.json
~~~

The command validates required numeric columns, positive time/viscosity and time ordering, then prints observed ranges and an input hash. It does not fit a model or infer diffusivity.

## Method

~~~mermaid
flowchart TD
    A["Pressure, temperature and time series"] --> B["Solubility and constitutive fits"]
    B --> C["Concentration-to-viscosity relation"]
    D["Radial diffusion solution"] --> C
    C --> E["Physics-informed torque model"]
    E --> F["Fit transport parameters"]
~~~

| File | Role |
|---|---|
| [CO2Fxn.py](CO2Fxn.py) | Solubility interpolation and Cross/WLF-style rheological fits. |
| [CO2V10inverse.py](CO2V10inverse.py) | Inverse experiment with trainable log-diffusivity and scaling parameters. |
| [runFile.py](runFile.py) | Historical batch training: Adam followed by L-BFGS. |
| [CO2V10.py](CO2V10.py) | Related model variant. |
| [TrainingData/](TrainingData/) | Time-series CSVs and supporting spreadsheets. |
| [figures/](figures/) | Saved research plots. |
| [PreviousVersions/](PreviousVersions/) | Earlier experiments retained for context. |

## Data conventions

| CSV field | Meaning in this implementation |
|---|---|
| Time(min), t1 | Elapsed minutes and seconds; the inverse model log-scales t1. |
| eta | Viscosity response; verify instrument units against the original experiment. |
| Pressure, Temperature | Experimental condition. Supporting solubility imports convert MPa to bar and kelvin to Celsius. |
| tau | Torque response, normalized by its maximum during model ingestion. Verify original torque units before reuse. |
| r | Radial coordinate supplied to the model; included series use the outer normalized location. |
| H, t | Additional geometry/scaled-time fields retained in the CSV; use differs between variants. |

## Reproducing the model

Read [the reproduction notes](docs/REPRODUCIBILITY.md) before training. The original environment was not locked, and the code uses TensorFlow-specific DeepXDE operations. The lightweight preview and the historical training stack have different requirements.

For earlier exploration, see the [high-pressure rheology notebooks](https://github.com/khperera/Co2-HighpressureRHEO).

## Scientific scope

A response fit does not independently validate an inferred diffusion coefficient. Quantitative reuse needs verified units/data provenance, an appropriate classical or analytic baseline, and sensitivity/identifiability checks. There is no packaged held-out benchmark or uncertainty estimate here.

The preview is checked in CI against an included CSV. Existing research data and outputs are preserved. No project redistribution license is currently declared; comparison figures and third-party inputs need their original attribution.
