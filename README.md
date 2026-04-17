# ant-dwell-time

Analysis code for the paper:

> Crosscombe, M.; Horiguchi, I.; Dobata, S.; Ikegami, T. Dwell Time Outperforms Social and Chemical Predictors of Behavioural Transitions in Ants. *Entropy* **2026**, *28*, 451. https://doi.org/10.3390/e28040451

Fits hazard models to stop and start transitions in clustering *Pristomyrmex punctatus* colonies and compares the predictive value of dwell time against neighbourhood and stigmergy features. Three colonies (KA050, KB050, KC048) were tracked in a 10 cm arena for 4 hours each, with recording starting immediately after colony placement.

## Dataset

Time-lapse videos, 60 Hz tracked positions, and 10 Hz processed trajectories are deposited on Zenodo:

**DOI:** [10.5281/zenodo.19630797](https://doi.org/10.5281/zenodo.19630797) - https://zenodo.org/records/19630797

Download the archives into `data/` under this repo root (see [analysis/README.md](analysis/README.md) for the exact layout the pipeline expects).

## Quick start

Using pixi (recommended - handles JAX and all scientific dependencies):

```bash
pixi install
pixi run reproduce
```

Or with plain pip:

```bash
pip install -r analysis/requirements-analysis.txt
python -m analysis.reproduce_paper
```

Figures are saved to `data/paper_figures/`. See [analysis/README.md](analysis/README.md) for per-stage usage and configuration.

## Citation

If you use this code or data, please cite both the paper and the Zenodo dataset:

```bibtex
@article{Crosscombe2026,
  author  = {Crosscombe, Michael and Horiguchi, Ilya and Dobata, Shigeto and Ikegami, Takashi},
  title   = {Dwell Time Outperforms Social and Chemical Predictors of Behavioural Transitions in Ants},
  journal = {Entropy},
  volume  = {28},
  number  = {4},
  pages   = {451},
  year    = {2026},
  doi     = {10.3390/e28040451}
}

@dataset{Crosscombe2026Data,
  author    = {Crosscombe, Michael and Horiguchi, Ilya and Maruyama, Norihiro and Dobata, Shigeto and Ikegami, Takashi},
  title     = {Ant-arena tracking dataset: {\it Pristomyrmex punctatus}, three colonies},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.19630797},
  url       = {https://zenodo.org/records/19630797}
}
```

## Licence

Code is released under the MIT Licence (see [LICENSE](LICENSE)).
Dataset is released under CC-BY-4.0 (see the Zenodo record).
