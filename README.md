# FOUR COLORS: code of the experiments

This package contains the code for all experiments, figures with data, and result tables of the accompanying article and its supplementary material. Public data, trained models, and results are not included. The code downloads nothing: the data are obtained from the sources below, and the results are computed by the commands below.

FOUR COLORS infers which sensor has sent a message from the reading and a short tag. The tags come from a nested coloring of a graph whose edges are the risks of confusing two sensors, and a device sends its unique address in a longer frame if a confusion remains likely.

## 1. Environment

Python 3.13 on Linux, CPU only. The versions of the packages are in `requirements.txt`, and a CPU build of PyTorch is sufficient.

```
python -m venv env
. env/bin/activate
pip install -r requirements.txt
```

The seeds are fixed. Other versions of the packages can change the trained models and the last digits.

## 2. Input data

Create a folder `RAW` with one subfolder for each source, named as below, and place the original files in it without unpacking them. Three archives are saved under the short names given in the table. The files take about 6 GB. The checksums belong to the versions that were used for the article.

| Subfolder | Network (name in the code) | Files in the subfolder | Source | MD5 |
|---|---|---|---|---|
| `6563114` | heat meters (`heat`) | `heat.zip`, original name `3_years_3021_smart_heat_meters_residential_denmark.zip` | https://zenodo.org/records/6563114 (version 1.1.0), described in doi:10.1038/s41597-022-01502-3 | `e32a9216f2d3243e7cf9f6ca5ffad685` |
| `11067676` | museums (`museum`) | `Klimadata.zip` | doi:10.5281/zenodo.11067676 | `88400ae6020bd54a5802731fffa6cc6a` |
| `7615376` | workplaces (`work`) | all 121 files `Ta_data_workplace_*.csv` | doi:10.5281/zenodo.7615376 | |
| `23317530` | school (`school`) | `school_open_data_EST.zip` | doi:10.5281/zenodo.23317530 | `e365503bc53e3bf3ce89c45394c4598b` |
| `4672313` | Alpine valley (`valley`) | all 17 files `20*_hobo.nc` | doi:10.5281/zenodo.4672313 | |
| `4965459` | snow basin (`snow`) | `ar.zip`, original name `American_River_sensor_network_2014-2017.zip` | https://zenodo.org/records/4965459, copy of doi:10.6071/M39Q2V | `257a619940e8a296af1475cd1659284b` |
| `4656091` | home power (`homes`) | `london_smart_meters_dataset_without_missing_values.zip` | doi:10.5281/zenodo.4656091 | `8a559db1006c96b17a11ddf7f5003827` |
| `5724362` | freeways (`traffic`) | `PEMS-BAY.csv` | doi:10.5281/zenodo.5724362 | `c8dea58987a5882e946217c22fdb8256` |
| `15356528` | hospital rooms (`hospital`), design network | `Ti_filled.csv` | doi:10.5281/zenodo.15356528 | `f2899a8fb25a71e782e565367af81b22` |
| `12732565` | street-level weather (`freiburg`), design network | `Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv` | doi:10.5281/zenodo.12732565 | `840a2f677d43b1298f50f40f0a250d98` |
| `15878605` | urban CO2 (`co2`), design network | `hourly_icos_cities_removed_outliers.csv` | doi:10.5281/zenodo.15878605 | `be0a547b490695c202fc88058556def7` |
| `uci` | electricity customers (`load`), design network | `eld.zip`, original name `electricityloaddiagrams20112014.zip` (contains `LD2011_2014.txt`) | UCI Machine Learning Repository, doi:10.24432/C58C86 | `0f0fd085f742acd4f36687e7c071e521` |

The design networks were used only to choose the settings. They are needed for the steps `train`, `design`, and `summaries`.

## 3. Conditions of the article

The code uses these conditions without further options.

| Network | Sensors | Interval | Installation / operation (days) | Resolution |
|---|---|---|---|---|
| heat meters | 128 | 1 h | 60 / 30 | 1 kWh |
| museums | 128 | 1 h | 60 / 30 | 0.1 °C |
| workplaces | 58 | 1 h | 60 / 30 | 0.1 °C |
| school | 55 | 15 min | 28 / 7 | 1 ppm |
| Alpine valley | 47 | 15 min | 28 / 7 | 0.1 °C |
| snow basin | 94 | 15 min | 28 / 7 | 0.1 °C |
| home power | 128 | 30 min | 40 / 14 | 0.02 (log10) |
| freeways | 128 | 15 min | 28 / 7 | 0.1 mile/h |

- **Split.** The series are divided in time. The models, the confusion graph, the code table, and the constants of the device rule come from the installation period, and all accuracies are computed in the period of operation that follows it.
- **Repetitions.** The repetitions 0, 1, and 2 differ in the losses, in the training, and, if more than 128 sensors are available, in the sensors that are drawn. Comparisons between methods and between codes and the cost of the identity use all three. The other analyses use repetition 0.
- **Losses.** Each message is lost independently with a probability of 5 % unless other losses are examined.
- **Share of long frames.** The threshold is set on the received messages of the period of operation such that the stated share of them is long. The step `robustness` also computes the results with a threshold from the installation period.
- **Accuracy.** Shares refer to the received messages, 12 slots after each message. An assignment counts as correct if the reading of the chosen sensor equals the received one. For the strict accuracy, only the true sender counts.
- **Averages.** The mean over the repetitions is computed for each network, and all networks have the same weight in the mean over the networks.

**Cost of the identity with the true sender as the only correct answer.** The required strict accuracy is 99 %. For each network, each repetition, and 0 to 6 free bits `s`, the code searches the smallest share of long frames on a grid of 1/64 that reaches it. This share is the number of additional bytes per message, because a long frame has one byte more. The limit of unique addresses for the same strict accuracy is `0.99 - 2^s / N`. If a unique address of `D` bits fits into the free bits (`s >= D`), both costs are zero, which holds for all networks with 7 free bits. The two compared values of the article are the means over the eight networks and over 0 to 7 free bits with equal weight. They are written to `RESULTS/strict_summary.json` as `ours` (also averaged over the three repetitions) and `unique99`, and the values for each network and each number of free bits as `mean` and `limit99`.

## 4. Running

All experiments, figures, and tables:

```
python run_all.py --raw RAW --cache CACHE --results RESULTS --processes 2
```

A quick test with the files of two small networks and one repetition:

```
python run_all.py --raw RAW --cache CACHE_TEST --results RESULTS_TEST --networks work,valley --repetitions 0 --steps prepare,train_main,comparison
```

Only the experiment with the true sender as the only correct answer, including other numbers of sensors and the threshold from the installation period:

```
python run_true_sender_cost.py --raw RAW --cache CACHE --results RESULTS --processes 2
```

For the two compared values alone, `--steps prepare,train_main,cost,cost_summary` is sufficient in this command.

Each job uses one thread, and `--processes` sets the number of jobs that run in parallel. Each finished job leaves one small file in `RESULTS` and is skipped in the next run, so an interrupted run can be started again with the same command. Delete the file of a job to compute it again. If the step `prepare` itself was interrupted, delete the files `CACHE/series_*.npz` first. The steps `cost_summary`, `equal_readings`, `summaries`, `figures`, and `tables` need the results of all networks and repetitions.

### Steps in their order

| Step | Content | Output in `RESULTS` | Used in |
|---|---|---|---|
| `prepare` | public files to one array per network (design networks: in `train`) | `CACHE/series_*.npz` | Tables I and S-II |
| `train` | prediction models, confusion graphs, code tables | `CACHE/com_*.pkl` | all experiments |
| `comparison` | equal tag lengths, frames of 2 and 3 bytes, all comparison methods | `fixedcmp`, `frames`, `factorial`, `rival`, `main` | Figs. 3, 4, and 7, Tables II and S-IV to S-VIII |
| `parts` | parts of the method removed, other tag lengths in the short frame | `parts2`, `widths` | Fig. 7, Tables S-XIII and S-XVI |
| `robustness` | losses, bursts, swapped devices, length of the installation, ten months, threshold from the installation period, certainty of the decisions | `robust`, `gaps`, `rivalloss`, `install`, `months` | Fig. 8, Tables S-X, S-XI, and S-XVII to S-XX |
| `conditions` | other numbers of sensors, other intervals, two quantities | `conditions`, `sizes` | Fig. 6, Tables S-XXII and S-XXIII |
| `cost` | true sender as the only correct answer: smallest share of long frames for 99 %; the same search if an equal reading is accepted; simulated unique addresses | `extra99`, `strict99`, `strictfull`, `unique`, `same99` | Figs. 5 and 6, Tables S-XIV, S-XV, and S-XXV |
| `cost_sizes` | the same search for other numbers of sensors, thresholds from the installation period | `strict99`, `strictinst` | Fig. 6, Table S-XXIII, Section S-VI |
| `cost_summary` | collects and checks the entries of `cost` | `strict_summary.json` | Figs. 5 and 6, Tables S-XIV, S-XV, and S-XXV |
| `time` | decoder time, one process | `scale` | Table S-XXIV |
| `entropy`, `equal_readings` | identity entropy and its reduction due to equal readings | `entropy_wt.json`, `ties` | Figs. 3 and 6, Tables S-I, S-XXI, and S-XXII |
| `shortened` | unique addresses with shortened readings, arrival times as evidence | `shortened.json` | Tables S-XXV and S-XXVI |
| `design` | checks of the settings in the design networks | `design`, `gaps` | Sections S-II and S-III |
| `summaries` | errors of the resulting series, errors by time of day, readings shown in the figures | `harm.json`, `hours_traffic.json`, `moves_base.json`, `*.npz` | Figs. 1 and 7, Tables S-IX, S-XII, and S-XVIII |
| `figures` | Figs. 1 to 8 as PDF | `figures` | |
| `tables` | rows of all result tables as LaTeX, quoted numbers in `values.json` and on the screen | `tables` | |

The steps `prepare` to `comparison` can be restricted with `--networks` and `--repetitions`, and so can `parts`, `robustness`, and `cost`. The environment variables `FC_FIG` and `FC_TAB` set other folders for figures and tables. The figures of the article use the font Inter, which is not included. It is used if the TrueType files of its styles Regular, Medium, SemiBold, Bold, and Italic are placed in `figures/fonts`, and a default font is used otherwise.

## 5. Files

- `run_all.py`, `run_true_sender_cost.py`: entry points; `settings.json`: networks, repetitions, and the settings of the method and of the experiment with the true sender
- `src/plan.py`: steps and their jobs; `src/common.py`: helpers of all experiments; `src/pool.py`: parallel processes
- `src/data.py`, `src/prepare.py`: readers for the public files, arrays of the networks; `src/study.py`, `src/train.py`: installation period and trained models
- `src/model.py`: prediction model (5), recovery (6), swap probability (7), and chain decoder (12), (13); `src/core.py`: compiled kernels for these parts, for the coloring (8), and for the Bethe approximation; `src/tags.py`: codes and the rule of the device (9) to (11)
- `src/twosize.py`: frames of two sizes and most experiments; `src/frames.py`, `src/estimators.py`, `src/baselines.py`: comparison methods; `src/gaps.py`, `src/rivalloss.py`: heavy losses, certainty
- `src/strict99.py`, `src/same99.py`, `src/strict99_sizes.py`, `src/strict_summary.py`, `src/cost3.py`: cost of the identity
- `src/entropy_wt.py`, `src/ties.py`: identity entropy; `src/shortened.py`: shortened readings and arrival times; `src/design_checks.py`: design networks; `src/summaries.py`: evaluation of stored assignments
- `figures/`: one script for each figure (Fig. 2 is a schematic without data); `tables/make_tables.py`: result tables

## 6. Names in the code

| In the code | In the article |
|---|---|
| `commission`, `T0` | installation period |
| `settled`, `final` / `now` | accuracy after 12 further slots / at the end of the slot |
| `strict` | strict accuracy, only the true sender is correct |
| `same` | a sensor with the same reading is also accepted |
| `share`, `q`, `long` | share of long frames |
| `b`, `D` | tag bits in the short frame, bits of the unique address |
| choice `rule` / `step` / `turn` | rule of the device / change only / regular intervals |
| `surprise`, `periodic`, `rival` | event-triggered address, periodic address, event-triggered address with our decoder |
| `Hopping`, `spatial`, `static` | random codes, correlation reuse, constant random tag |
| `neural`, `gbm`, `gumbel`, `linker` | our prediction model, LightGBM, Sinkhorn, linking by content |
| `tail`, `crowd`, `lcr`, `offsets` | exponent 3/2, density, its logarithm, and offset in (10) and (11) |
| `a` | negative threshold (up to the tag lengths) in (11) |
| `EPS`, `EPS1`, `G` | recovery weight in (6), longest gap |

## 7. Origin of the code

The comparison methods are compact implementations of the principles of the methods that the article cites, written for this study. They do not contain code of the original authors. The packages in `requirements.txt` keep their own licenses, and the data keep the terms of their sources.
