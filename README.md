# WITNESS: Multi-modal Wi-Fi Fault Diagnosis Benchmark

This repository contains the benchmark preprocessing code and the NORMAL, TS, and LLM methods for detection, classification, localization, and reasoning consistency.

## Setup

Use Python 3.10 or 3.11. Run the commands below from the repository root.

~~~sh
python -m pip install -r requirements.txt
~~~

The companion **dataset.zip** archive contains a top-level `dataset/` directory. Place the archive next to this README and extract it at the repository root once. If `dataset/` is already present, use that copy.

~~~sh
python -m zipfile -e dataset.zip .
~~~

~~~text
dataset/
  h2h/
    network_data_anonymized.pkl
    preprocess_data/
      ML/{train,test}/{iperf,tcpdump,warning}_dataset.pkl
      TS/{iperf,tcpdump,warning}_x.npy
      TS/{y_type.npy,y_node.npy,label_names.pkl}
  iot/
  adhoc/
methods/
  NORMAL/    Conventional baseline entry point
  ML/        Implementation of the five NORMAL models
  TS/        LSTM, GRU, and CNN
  LLM/       Node-state prompts, distillation, and reasoning consistency
preprocessing/
~~~

The large dataset files travel with the dataset release archive. The small LLM weights and score arrays are included in the source repository. Load PKL files from the trusted WITNESS release or your own preprocessing runs.

## Reproduce the paper's H2H split

The main experiments below use the provided split of 4,104 training and 1,027 test samples. Detection uses Fault as the positive class. Classification and localization report Macro-F1 on the 700 faulty test samples. Each task preserves the original train/test assignments.

~~~sh
# NORMAL: LR, RF, SVM, KNN, and MLP
python -m methods.NORMAL.main --dataset h2h

# TS: LSTM, GRU, and CNN
python -m methods.TS.main --dataset h2h

# LLM: verify the frozen inputs and run the 12 single-modality WEF1 evaluations
python -m methods.LLM.main verify
python -m methods.LLM.main reasoning

# LLM: reproduce student selection and train the three downstream MLPs for one cell
python -m methods.LLM.main distill --model gpt --modality warning
~~~

The three release modality names are `iperf` (Metrics), `tcpdump` (Traces), and `warning` (Events). NORMAL also accepts `--dataset iot` and `--dataset adhoc` with the corresponding released ML split. See `--help` to select models, modalities, tasks, and output paths. The default output folders for NORMAL, TS, LLM, and regenerated inputs are under `methods/outputs/`. When TS uses a nondefault epoch count, the run folder name includes that count. Use a fresh output directory when repeating a run.

The original archive labels 200 ad hoc `LinkFailure` records as `Normal`. The loader recognizes these records from their sample identifiers and existing nonzero faulty slots. This matches the corrected ad hoc release labels.

Retraining uses the supplied split and configured seed. The reported paper table is a historical reference for comparison. For example, the fixed-split rerun gives Events MLP localization Macro-F1 of 0.6773, and the paper table displays 0.69.

The released H2H sequence cache predates explicit sample IDs. The TS entry point recovers the saved row ordering from the original split permutation and checks fault types and node labels against the fixed ML split. It reads sequence batches from disk and uses the released sequence values. The released cache's original length and normalization statistics were computed before splitting. For a fresh cache with training-only statistics, use the preparation commands below.

Optional charts from new CSVs:

~~~sh
python -m methods.ML.plot_results
python -m methods.TS.plot_results
~~~

## LLM stages

The default commands run locally from the saved numerical outputs. `reasoning` scores the saved LLM responses against the learned reference network. It excludes padded slots, calibrates one threshold per state using only the paired training samples, and then applies those thresholds to the held-out samples. `distill` uses a separate set of saved teacher responses from the updated diagnosis experiments. Its fit and validation groups are inside the outer training split. The bundled weights and caches contain numeric arrays and hashed sample identifiers.

~~~sh
# Train the 72-to-10 reference network using the original 150-epoch configuration
python -m methods.LLM.main train-reference
python -m methods.LLM.main reasoning --weights methods/outputs/LLM/reference_weights.npz --output methods/outputs/LLM/retrained_reasoning.json
~~~

To run a new teacher, export the node prompts and run them with your chosen model runtime. The request text includes only anonymous node positions and node observations. It uses a deviation reference fitted to Normal training samples.

~~~sh
python -m methods.LLM.main prepare-prompts --modality warning --partition train --output-dir methods/outputs/LLM/prompts/warning_train
python -m methods.LLM.main prepare-prompts --modality warning --partition test --output-dir methods/outputs/LLM/prompts/warning_test
~~~

For each output line, retain the request's `request_id` and the model's `node_id` and `features` object with the ten scores. Import each partition with `python -m methods.LLM.main import-scores --index <prompt_index.npz> --responses <responses.jsonl> --output <scores.npz>`. Pass the imported train and test archives to `reasoning --models <family> --modalities warning --scores <train.npz> <test.npz>`. Pass just the training archive to `distill --scores <train.npz>`. See [the asset manifest](methods/LLM/assets/manifest.json) for input checksums and score coverage.

## Regenerate preprocessing outputs

The paper replay commands use the published data as supplied. The commands in this section produce a separate set of features. Keep the released split in place when reproducing paper results.

~~~sh
# Optional: pack extracted and converted sample folders.
python -m preprocessing.transfer_to_pkl_anonymized --dataset h2h --root-dir dataset/h2h/raw

# Regenerate ML feature vectors with the released IDs and training-only scaling.
python -m preprocessing.pre_deal_all_modalities_split --dataset h2h --split-dir dataset/h2h/preprocess_data/ML

# Regenerate time series using the fixed split and training-only length/min-max statistics.
python -m preprocessing.TS.preprocess --dataset h2h

# Train on regenerated data.
python -m methods.NORMAL.main --data-dir methods/outputs/preprocessing/h2h/ML --csv-dir methods/outputs/NORMAL_regenerated/csv
python -m methods.TS.main --data-dir methods/outputs/preprocessing/h2h/TS --csv-dir methods/outputs/TS_regenerated/csv
~~~

For packing, `--root-dir` must point directly to the extracted sample folders. This step expects converted per-node files including CICFlowMeter flow CSVs. The numerical preparation commands default to the released `network_data_anonymized.pkl`. Pass `--input-pkl` to use a newly packed file. The ML generator uses the existing per-feature maximum-absolute scaling rule, with special handling for time fields. The TS generator preserves the 25 selected trace fields, fits lengths on training sequences, and uses ten time steps for warning sequences. Regeneration loads the intermediate pickle into memory. Use the shipped preprocessed files to run the methods without rebuilding it.
