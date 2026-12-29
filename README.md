# Particle Reallocation Search for hyperparameter tuning of particle filters

Naoki Hiramoto, Genta Ueno and Daisuke Murakami

This repository contains two versions of the experiments. Choose the directory that matches the manuscript you are reading.

| Version | Contents |
| --- | --- |
| [Revised manuscript](revised/README.md) | Eight test problems, six baselines, ablation, early elimination, EnKF comparisons and sensitivity analysis. Includes synthetic datasets and the recorded GPU runs. |
| [Original preprint](preprint/README.md) | Archived code, inputs and results, including the original Lorenz-63 and Lorenz-96 experiments and the regularized particle filter experiment. |

## Recreate the revised figure and results tables

Run the following commands from the repository root with Python 3.11. A GPU is optional for this step.

```bash
cd revised
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

Open `output/reference/fig_cost.png` and `output/reference/tables/`. For instructions on running the simulations from scratch, see the [revised guide](revised/README.md).

For the preprint, change to `preprint/` and follow its archived README in a separate environment. Its section numbers and computing instructions apply to the original code. The PBS commands are examples for a cluster. In the original implementation some random draws can depend on the thread count.

## License

See [LICENSE](LICENSE) for the project license. The adapted modRSW solver also carries [Thomas Kent's MIT notice](revised/LICENSE-modRSW.txt).
