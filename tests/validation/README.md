# PsyStat validation suite (real data vs. R)

Runs PsyStat's own analysis modules headless (Qt offscreen) on real datasets and compares the numbers the app displays with R.

## Requirements
* Python: PyQt6, numpy, pandas, scipy, statsmodels, semopy, pingouin, scikit-learn, matplotlib
* R >= 4.3 with: lavaan, psych, GPArotation, mclust, qgraph, BayesFactor, glmnet, forecast, car, emmeans, afex, lme4, lmerTest, performance, mice, MASS, nnet, pwr, e1071, nortest, jsonlite

## Run
```
cd real
export PSY=/path/to/psystat.py          # file under test
Rscript ref_b1.R; Rscript ref_b1b.R; Rscript ref_b2.R; Rscript ref_b2h.R; Rscript ref_b3.R; Rscript ref_sem.R
Rscript ref_cfa_ordinal_groups.R; Rscript ref_mixed_mi.R; Rscript ref_mixed_factor.R   # regenerate R references
python3 b1.py; python3 b1_all.py; python3 b2_all.py; python3 b2f.py; python3 b2g_cmp.py; python3 b2h.py
python3 b3_cfa.py; python3 b3_efa.py; python3 b3_growth.py; python3 b3_sem.py
```
Each script prints a table `module | stat | app | R | absdiff | status` and writes `allres_<script>.csv`.
Tolerance: the app prints 3 decimals, so statistics must agree to max(0.0011, 0.15 %); Monte-Carlo quantities (bootstrap CIs) use a wider, stated tolerance.

`lpa_part.py` + `lpa_cmp.R`: the latent-profile EM engine and the script that starts R's `mclust::me()` from identical partitions.
Datasets: base R (airquality, mtcars, ToothGrowth, PlantGrowth, sleep, WWWusage, Nile, USArrests, iris), MASS (Boston, birthwt, housing), lme4 (sleepstudy),
psych (bfi), lavaan (HolzingerSwineford1939, Demo.growth, PoliticalDemocracy), mclust (banknote), mice (nhanes, boys). `ref_cfa_ordinal_groups.R`, `ref_mixed_mi.R` and `ref_mixed_factor.R` are the references of `tests/test_new_models.py`.
