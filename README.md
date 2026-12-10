# fintech-adoption-fairness-audit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25029336.svg)](https://doi.org/10.5281/zenodo.25029336)

Replication materials for:

> Bani Hani, M. (2026). *Explainable Artificial Intelligence for FinTech Adoption: Consumer Segmentation, Digital Payment Behavior, and Algorithmic Fairness in Emerging Economies*. Working paper.

Contact: Mohammad Bani Hani, Independent Researcher, Amman, Jordan (mbanihani089@gmail.com)

## Data access

The study uses individual-level data from the **Global Findex Database 2025** (fieldwork 2024), with the 2021 wave as a robustness sample. The World Bank owns these microdata and distributes them through its Microdata Library under its own terms of use. **This repository does not contain or redistribute any Findex microdata.** To replicate the study, download the files yourself after accepting the World Bank's terms:

- Global Findex 2025 microdata: https://microdata.worldbank.org/catalog/7860 (DOI: https://doi.org/10.48529/bk9n-8r43)
- Global Findex 2021 microdata: World Bank Microdata Library, Global Findex collection
- Country-level Findex data and questionnaires: https://www.worldbank.org/en/publication/globalfindex/download-data

## Repository layout

```
code/      Python pipeline (run_all.py runs scripts 01 to 11 in order)
data/      derived data and public country indicators (no Findex microdata)
raw/       not included: put the two Findex microdata zip files here
results/   final/        results of the final paper (aggregate tables, CSV)
           first_round/  first-draft results that the paper still uses (barriers, scams, 2021 and any-payment robustness)
figures/   Figures 1 to 5 of the paper (fig0_framework.png is the conceptual framework)
stata/     Stata 14 do-file for Table 5 and descriptive tables
```

All files in `results/` and `figures/` are aggregates (by country, region, segment or group). None holds respondent-level data.

### data/

| File | Content | Source |
|---|---|---|
| `segment_assignments_2024.csv` | Consumer segment of each of the 79,361 adults in the final sample, keyed by `wpid_random` and `economycode` | This study (k-means); no Findex responses |
| `country_controls_2019_2024.csv` | Raw WDI and WGI indicator values, 2019 to 2024, as downloaded | World Bank WDI and WGI |
| `country_controls_2021_2024.csv` | The 14 country indicators for the 79 sample economies, as matched to each wave | Derived from the file above |
| `economies_in_sample.csv` | The 79 economies in the final sample, with region and respondents | Derived |
| `excluded_economies.csv` | The 15 emerging economies dropped, with the reason | Derived |
| `variable_dictionary.csv` | Every variable of the final analysis dataset, with label, coding and source | Derived |

## Replicating the results

1. Download from the World Bank Microdata Library, after accepting its terms, and place in `raw/`:
   - `WLD_2024_FINDEX_v02_M_STATA14.zip` (Global Findex 2025)
   - `WLD_2021_FINDEX_v03_M_Stata.zip` (Global Findex 2021)
2. Install the packages in `requirements.txt` (Python 3.13 was used).
3. From the repository root run `python code/run_all.py`. The scripts run in one Python session because later steps use objects built by earlier ones:

| Script | Step |
|---|---|
| `01_load_and_recode_findex.py` | Load both Findex waves, keep emerging economies, recode variables |
| `02_country_controls_and_sample.py` | Merge country indicators, drop economies and incomplete respondents |
| `03_segmentation.py` | K-means segmentation (3 to 7 segments), segment profiles |
| `04_model_and_shap_v1.py` | First-round LightGBM, logit benchmark and SHAP |
| `05_fairness_and_extensions_v1.py` | First-round fairness audit, remedies, barriers, scams, regions, 2021 and any-payment robustness |
| `07_revision_models.py` | Segmentation robustness (latent classes, k-means without payment channels), weighting, nested-tuned prospecting and full models, fixed-effects logit with AMEs, SHAP |
| `08_revision_fairness_and_figures.py` | Fairness audit with country-bootstrap intervals, held-out group thresholds, targeting-share sweep, Figures 1 to 4 |
| `09_regional_results.py` | Regional and MENA results, predicted adoption |
| `10_check_marginal_effects.py` | Check of AMEs as discrete 0-to-1 changes |
| `11_conceptual_framework.py` | Conceptual framework diagram (Figure 1) |

The full run can take several hours, mostly for the nested model tuning and the bootstrap intervals. Random seeds are fixed (42).

### Stata

`stata/xai_fintech_stata14.do` reproduces Table 5 (coefficients, odds ratios and average marginal effects with country-clustered standard errors), the segment profiles, the scam logit and the regional tables. It needs `analysis/model_data_2024.csv`, written by script 03, and `data/segment_assignments_2024.csv`. The machine-learning parts cannot be run in Stata 14.

## Sources to cite

- Bani Hani, M. (2026). *Replication materials for "Explainable artificial intelligence for FinTech adoption"* [Data set and software]. Zenodo. https://doi.org/10.5281/zenodo.25029336


- Klapper, L., Singer, D., Starita, L., & Norris, A. (2025). *The Global Findex Database 2025: Connectivity and financial inclusion in the digital economy*. World Bank. https://doi.org/10.1596/978-1-4648-2204-9
- World Bank. (2025). *The Global Findex Database 2025* [Data set]. World Bank Microdata Library. https://doi.org/10.48529/bk9n-8r43
- World Bank. (2026). *World Development Indicators* [Data set]. https://databank.worldbank.org/source/world-development-indicators
- Kaufmann, D., Kraay, A., & Mastruzzi, M. (2011). The Worldwide Governance Indicators: Methodology and analytical issues. *Hague Journal on the Rule of Law, 3*(2), 220–246. https://doi.org/10.1017/S1876404511200046

## Licence

Derived data, results and figures: CC BY 4.0. Code: MIT. See `LICENSE.md`. To cite this package, use `CITATION.cff` or the DOI above.

## Terms

Users of the Findex microdata must follow the World Bank Microdata Library terms of use, which do not allow redistribution of the data. The World Development Indicators and Worldwide Governance Indicators are public World Bank data; cite them as above. The derived files in this repository may be used for research with citation of the paper.
