# FedTrustX: federated learning for fracture-recovery prediction

This is the code for the second phase of my final-year project. The project site, where the simulator runs in your browser, is at https://vidhusanv17.github.io/fedtrustx-fracture-recovery/

In the first phase we built a model that looks at a lower-limb X-ray together with clinical measurements (muscle strength, Timed Up and Go, physiotherapy adherence, nutrition) and predicts how the patient will recover: a bone healing score, a muscle recovery score, a mobility index, the risk of delayed recovery and the days to independent mobility. That model was trained in one place on one dataset.

Hospitals can't pool X-rays and patient records, so this phase trains the same model across hospitals with federated learning. Each hospital trains on its own data and sends only model updates to a server. The catch is that the server then has to trust every hospital. One site with wrong labels, a broken pipeline or bad intent can pull the shared model off course. FedTrustX is my attempt at a server-side rule that deals with this without shutting out hospitals whose patients are simply different.

**Everything here runs on synthetic data. There is no patient data in this repository, and none of the numbers below say anything about real patients.**

## How the rule works

Each round every hospital sends its update, and the server does five things.

1. It measures how well the direction of each update agrees with the others (the median cosine similarity with every other hospital's update) and turns that into a score between 0 and 1, relative to the median hospital.
2. It keeps a reputation for each hospital, a moving average of its scores. The trust used in a round is the lower of the reputation and that round's score, so a good record can't be spent on one bad update.
3. It quarantines a hospital whose reputation falls below 0.3. A quarantined hospital still receives the model and is still scored, and it comes back once its reputation is above 0.6.
4. It clips every update to the median update size and averages the rest, weighted by trust and sample count.
5. If fewer than half of the hospitals agree with the rest, there is nothing to base trust on. The server then takes a plain coordinate-wise median step and leaves the reputations alone.

Every decision is logged per hospital and round: scores, reputation, weight, quarantine state and how much each piece of evidence contributed. A hospital that was down-weighted can be told why.

## What's in the repository

- `src/fedtrustx/aggregation.py`: FedTrustX and the rules I compare it with (FedAvg, coordinate-wise median, trimmed mean, Krum and Multi-Krum, FLTrust).
- `src/fedtrustx/attacks.py`: faulty hospitals. Flipped labels, shifted targets, noise, sign flip, scaling and the "a little is enough" attack.
- `src/fedtrustx/data.py`: the clinical features with fixed bounds for scaling (so no hospital has to share its minimum and maximum), IID, Dirichlet and quantity-skew partitions, patient-level splits, and the synthetic cohort.
- `src/fedtrustx/numpy_model.py` and `simulation.py`: the prediction heads written in NumPy, and a single-process simulator that plays the server and all hospitals.
- `src/fedtrustx/torch_model.py`: the full PyTorch model. DenseNet121 for the X-ray (first three blocks frozen, batch norm kept at each hospital), a small network for the clinical data, five outputs, Grad-CAM, and the code that picks the 2.5 million parameters that travel to the server.
- `experiments/run_tables.py`: runs the comparison and writes the tables.
- `index.html` and `site/`: the project site, a small dashboard. It loads Python in the browser with Pyodide and runs the simulator from `src/fedtrustx` as it is. `site/demo.py` is the glue between the pages and the simulator, and `site/sample-run.json` is the run the site shows before you press Run (`python site/demo.py site/sample-run.json` writes it again).
- `tests/`: unit tests for all of the above.

## Running it

```
pip install -e ".[dev]"
pytest
python experiments/run_tables.py --quick
```

The quick run takes about a minute on a laptop CPU. Leave out `--quick` for the full protocol (10 hospitals, 100 rounds). The PyTorch part needs `pip install -e ".[torch]"`.

To use your own data, save it with `fedtrustx.data.save_cohort` (clinical features in the order of `CLINICAL_FEATURES`, one image embedding per record, the four targets, the delayed-recovery label and the fracture severity grade) and pass the file with `--cohort`. `torch_model.image_embeddings` turns X-ray arrays into those embeddings.

## What I've found so far

I ran the full protocol on the synthetic cohort: 4,000 made-up records, 10 hospitals, 100 rounds, 3 seeds. In the attack runs 3 of the 10 hospitals are faulty and the data are split unevenly between hospitals (Dirichlet 0.5). The table shows the AUC for predicting delayed recovery, mean ± standard deviation over the seeds. The complete output is in `docs/synthetic-run.md`.

| rule | label flip | target shift | noise | sign flip | scaling | a little is enough |
|---|---|---|---|---|---|---|
| FedAvg | 0.691 ± 0.111 | 0.933 ± 0.009 | 0.934 ± 0.009 | 0.691 ± 0.159 | 0.763 ± 0.097 | 0.934 ± 0.009 |
| Coordinate-wise median | 0.914 ± 0.023 | 0.940 ± 0.007 | 0.941 ± 0.007 | 0.871 ± 0.062 | 0.938 ± 0.007 | 0.935 ± 0.004 |
| Trimmed mean | 0.900 ± 0.029 | 0.941 ± 0.006 | 0.941 ± 0.007 | 0.872 ± 0.062 | 0.938 ± 0.007 | 0.937 ± 0.004 |
| Multi-Krum | 0.927 ± 0.018 | 0.932 ± 0.003 | 0.935 ± 0.005 | 0.913 ± 0.015 | 0.936 ± 0.004 | 0.928 ± 0.006 |
| FLTrust (given 400 clean records) | 0.933 ± 0.004 | 0.937 ± 0.005 | 0.937 ± 0.003 | 0.930 ± 0.005 | 0.938 ± 0.005 | 0.936 ± 0.006 |
| FedTrustX | 0.925 ± 0.009 | 0.941 ± 0.007 | 0.941 ± 0.009 | 0.877 ± 0.062 | 0.938 ± 0.003 | 0.936 ± 0.004 |

What I take from it:

- FedAvg breaks under flipped labels, sign flips and scaling. Every robust rule holds up.
- FedTrustX lands where the coordinate-wise median and the trimmed mean do. It is a little better under flipped labels and behind Multi-Krum and FLTrust under sign flips. FLTrust is the only rule here that is handed clean data.
- With no faulty hospital, FedTrustX matches FedAvg on AUC (0.948 for both on an even split, 0.926 against 0.920 under strong label skew). Under strong label skew its error on recovery time is worse, 9.4 days against 6.8.
- It mostly left honest hospitals alone. In the 18 attack runs one honest hospital was quarantined once. In the runs with no faulty hospital none were on an even split, but under strong label skew one of the three runs quarantined 3 of its 10 hospitals at some point.
- The trust part did very little. Only 5% to 32% of the rounds had enough agreement between hospitals to use it, and the rest were median steps. Of the 54 faulty hospitals across those runs it quarantined one. In a smaller test with a cleaner signal (6 hospitals, 2 of them flipping signs, in `tests/test_simulation.py`) it quarantines both and no honest one.

The first version of the rule compared each update with the median of all updates, added a term for the size of the update, and let reputation fall faster than it recovers. It quarantined sign-flipping hospitals within three rounds. In runs with no faulty hospital at all it also quarantined between 55% and 100% of the honest ones at some point (2 seeds, same cohort), which is why I changed the defaults. The old settings are still available as `FedTrustXConfig(w_dir=0.6, w_mag=0.4, beta_down=0.6, reference="median")`.

So for now FedTrustX is a safe aggregation rule with an audit log. It is not yet a better one than the median. The open problem is getting usable trust evidence when single updates are noisy. Comparing updates accumulated over several rounds, instead of one round at a time, is what I want to try next.

## What's not done

- No real data yet. The Phase 1 dataset has to be documented and cleared for this use first.
- The PyTorch model has only been run on toy 64x64 images in the unit tests. It has not been trained for real.
- SHAP and LIME are not wired in yet. Grad-CAM is, and the site shows a simpler test that replaces one input at a time.
- It is a single-process simulation. There is no networking, secure aggregation or differential privacy.
