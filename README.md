# WildLens: wildlife monitoring from camera-trap images (CV + NLP)

WildLens takes camera-trap photos and turns each one into a **standard ecological record**: which species, how many, what they are doing, where, when, and anything unusual (a species that is rare at this site, an odd hour, a person at night). Then it writes a **short conservation summary** that cites a small knowledge base (RAG), and lets you **ask questions** about the records in plain English.

- **Computer vision**: MegaDetector finds animals, people and vehicles. Our own classifier, fine-tuned from ImageNet, names the species and behaviour of each animal.
- **NLP**: a retrieval system (TF-IDF or sentence embeddings) finds relevant passages. A small local LLM (or a template) writes the summary. A question-answering module understands questions about the records.

Data: [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) (training and evaluation), [WCS Camera Traps](https://lila.science/datasets/wcscameratraps) (a test on a different park).

```
photo ─► MegaDetector (YOLOv5) ─► boxes ─► crops ─► ResNet-50 / ViT ─► species + behaviour
                                                                           │
          site, time, infrared?, blurry? ───────────────────────────────►  record  ◄── anomaly rules (priors)
                                                                           │
                       knowledge base (corpus/*.md) ─► retrieval ─► summary with [1] [2] citations
                                                                           │
                                   records.jsonl ─► question answering ("how many zebras at night?")
```

---

## How to run

On Colab, open `notebooks/wildlens_colab.ipynb`. **Pick a T4 GPU runtime first** (Runtime → Change runtime type). Then upload `wildlens.zip` with cell 0. Every step below is one cell.

From a terminal, install first (MegaDetector is installed without its dependency list, because it pins an old protobuf that breaks Colab):
```
pip install -r requirements.txt
pip install --no-deps megadetector==10.0.29 ultralytics-yolov5==0.1.1
```
Then run in the project folder:

| Step | Command | What it makes |
|---|---|---|
| 1 | `python step1_download_data.py --seasons 1 2` | `data/manifest.csv`, `data/images/`, `data/priors.json` |
| 2 | `python step2_run_megadetector.py` | `data/md_results.json` (boxes) |
| 3 | `python step3_make_crops.py` | `data/crops/` + `crops.csv` |
| 4 | `python step4_train_classifier.py --model resnet50` | `runs/resnet50/best.pt` |
| 5 | `python step5_build_rag_index.py` | `data/rag_index/` |
| 6 | `python run_folder.py data/images --manifest data/manifest.csv --checkpoint runs/resnet50/best.pt --detections data/md_results.json` | `outputs/records.jsonl`, `records.csv`, `report.md` |
| 7 | `python ask.py outputs/records.jsonl "How many zebras were seen at night?"` | an answer with evidence |
| demo | `streamlit run app/streamlit_app.py` | the web demo |
| big run | `sbatch slurm/wildlens_full.sbatch` (PARAM Shavak) | everything above, with more data |

Evaluations: `evaluate_detection.py`, `evaluate_classifier.py --checkpoint ...`, `evaluate_anomalies.py`, `evaluate_rag.py`.
Offline check that everything runs: `python tests/test_smoke.py` (1–2 minutes, no internet).

`WILDLENS_DATA` and `WILDLENS_RUNS` (environment variables) move the data and runs folders, for example to Google Drive.

---

## Code walkthrough (file by file, in the order the data flows)

### Shared files
- **`config.py`**: every setting in one place: folder paths, download URLs, the list of species and behaviours, thresholds (detection 0.2, crop 0.3, ...), anomaly settings, model names. Nothing here runs; the other files read it.
- **`helpers.py`**: small helper functions used everywhere:
  - `download_bytes` / `download_file`: download with retries.
  - `load_image`, `shrink_image`: open a photo and resize it so its long side is 1280 px.
  - `read_photo_time`: reads the time from the photo's EXIF data.
  - `is_infrared`: night photos from the IR flash are grey, so the R, G and B channels are almost equal.
  - `sharpness`: **Laplacian variance**. The Laplacian is an edge-detection filter; a blurry image has weak edges, so a low variance.
  - `time_of_day`: day / twilight / night from the hour.
  - `box_touches_edge`: an animal cut off by the frame (partial animal).
  - `crop_box`: cuts a box out of the photo with 10% padding.
  - `parse_count` / `count_to_bin`: Serengeti counts look like "3", "11-50" or "51+".
  - `common_name`: "gazelleGrants" becomes "Grant's gazelle".

### Computer vision
- **`step1_download_data.py`**: builds the dataset.
  - `load_season_labels`: reads the COCO-style label file for a season (one row per image and species).
  - `add_eating_votes`: the "eating" votes are only in a separate volunteer file, so we join them on the capture ID.
  - `build_priors`: learns what is **normal** from all labels: how common each species is at each site, at which hours each species shows up, and usual group sizes. The anomaly rules use these.
  - `one_row_per_image`: turns the labels into one row per photo.
  - `choose_split`: train/val split **by camera site**, so we test on sites the model never saw.
  - `sample_images`: picks N images per species plus some empty ones.
  - `download_one_image`: downloads with many threads in parallel.
- **`step1b_download_wcs.py`**: the same for WCS images (other countries, other cameras). It maps scientific names to our species names and is used only for testing.
- **`step2_run_megadetector.py`**: runs **MegaDetector v5**, a YOLOv5 object detector trained on millions of camera-trap images. It gives boxes for animal / person / vehicle with a confidence. About 75% of camera-trap photos are empty, so this is also our empty filter.
- **`step3_make_crops.py`**: cuts out every animal box above the crop threshold and records whether it is partial, infrared, and the time of day. Labels in Serengeti are per photo, not per box, so for photos with one animal we keep only the best box.
- **`step4_train_classifier.py`**: the main CV model.
  - `MODELS`: ResNet-50 (a CNN with residual connections), ViT-small (a Vision Transformer: the image is cut into 16×16 patches and self-attention relates them), and EfficientNet-B0 (a small CNN).
  - `train_transforms`: **data augmentation**: random crop, flip, colour jitter, random greyscale and blur so day photos also look like night infrared ones, and random erasing (like grass in front of the animal). `test_transforms`: just resize and normalise with the ImageNet mean/std.
  - `CropDataset`: a PyTorch Dataset that returns (image tensor, species index, behaviour votes).
  - `SpeciesBehaviourNet`: **transfer learning**. A backbone pretrained on ImageNet gives a feature vector, then two small heads: `species_head` (softmax over species, cross-entropy loss) and `behaviour_head` (one sigmoid per behaviour, multi-label, binary cross-entropy against the fraction of volunteers who chose it).
  - Weighted sampling: night / infrared crops are drawn twice as often (`--night-weight 2`), because they are the hardest.
  - Mixed precision: on the GPU the forward pass runs in bfloat16 (16-bit), which halves memory and is faster.
  - `main`: the training loop with AdamW, a cosine learning-rate schedule, class weights for rare species, and label smoothing. It saves the best epoch by validation macro-F1.
- **`pipeline.py`**: puts everything together for one photo.
  - `load_models`: loads MegaDetector, the classifier, the priors, the RAG index and (optionally) the LLM.
  - `detect`: MegaDetector on the photo.
  - `classify`: species + behaviour for each crop, averaging the prediction with the flipped crop (test-time augmentation).
  - `summarise_animals`: groups boxes by species into observations, where count = number of boxes.
  - `process_image`: detect → classify → quality checks → anomaly rules → summary, then returns the **record** (fields listed in `schema/record.schema.json`).
- **`anomaly_rules.py`**: simple, explainable rules that compare a sighting with the priors.
  - `check_site`: the species is rare or never seen at this camera.
  - `check_hour`: the 3 hours around the photo hold less than a fifth of the sightings an even 24-hour spread would give (2.5%). Species active at all hours (zebra, spotted hyena) never get this flag.
  - `check_group_size`: the count is above the usual maximum (99th percentile).
  - `check_people_and_vehicles`: a person or vehicle, especially at night, is a possible poaching threat.
  - `threat_level`: none / low / medium / high.

### NLP
- **`rag.py`**: Retrieval-Augmented Generation, the retrieval part.
  - `read_document` / `split_into_chunks`: each `.md` file in `corpus/` (species facts, threats, guidelines) is split into passages of about 200 words.
  - `tokenize_and_stem`: lowercase, split into words, and **Porter stemming** (NLTK), so "poachers" and "poaching" both become "poach".
  - `make_tfidf_vectors`: the **TF-IDF** baseline. A word scores high if it is frequent in this passage but rare in the others.
  - `load_embedding_model`: **sentence embeddings** with MiniLM, a small BERT-style transformer. Sentences with similar meaning get similar vectors even when they share no words.
  - `normalise` + `search`: **cosine similarity**. With unit-length vectors it is just a dot product; we return the top-k passages.
  - `load_llm` / `generate`: a small instruction-tuned LLM (Qwen2.5) from Hugging Face, run locally with a system prompt (rules) and a user prompt (task), using greedy decoding.
- **`summary.py`**: writes the summary for one record. The facts sentence always comes from the template; the LLM only adds 1–2 sentences of background, and `check_llm_text` rejects it if it has no valid [n] citation, uses a claim word ("injured", "nocturnal", "endangered"...) that no source contains, or gives a different IUCN status from the fact sheet.
  - `template_summary`: **template-based text generation**: "Camera B05 on 28 Sep 2010 at 18:03 (twilight): 2 helmeted guineafowls (moving) recorded."
  - `retrieve_for_record`: builds search queries from the record (species, threat) and retrieves passages.
  - `rag_summary`: if an LLM is loaded, it writes the summary from the facts and the numbered sources (**prompt engineering**). The species, counts and time always come from the template, never from the LLM. `check_llm_text` is the **hallucination check** on what the LLM adds: we throw its text away if it has no valid citation, uses a claim word (such as "poach") that no source supports, or gives the wrong conservation status. (`keeps_the_facts` is only used by `evaluate_rag.py`, to measure finished summaries.) Otherwise, or without an LLM, `extractive_rag_summary` adds sentences taken directly from the retrieved passages (**extractive summarisation**), each with its [n] citation.
- **`question_answering.py`**: answers questions about many records.
  - `understand_question`: **intent classification** with keyword rules (count / where / when / list), and **named-entity recognition** with a gazetteer (a dictionary of species and site names, matched after stemming). Together these do **information extraction**: the question becomes a filter like `{species: [zebra], time_of_day: night}`.
  - `record_matches` + `answer_question`: filter the records and count with code (never with the LLM, which is bad at counting). Bursts of photos are counted once per event. The LLM, if loaded, only rephrases, and the numbers must stay the same.
- **`report.py`**: `group_into_events` merges photos from the same camera within 60 s into one event. `records_table` and `markdown_report` make the CSV and the Markdown report.

### Running and evaluating
- **`pick_gpu.py`**: asks `nvidia-smi` how much memory each GPU has free and prints the emptiest one (waits if none has enough). Needed because PARAM Shavak's GPUs are shared.
- **`compare_models.py`**: puts every trained model's evaluation side by side in one table (CNN vs Vision Transformer).
- **`free_disk_space.py`**: deletes the full-size training photos after cropping (for the disk quota on PARAM Shavak).
- **`slurm/`**: `setup_paramshavak.sh` (one-time setup) and `wildlens_full.sbatch` (the SLURM job). Every line is commented.
- **`run_folder.py`**: runs `process_image` on a whole folder and writes `records.jsonl`, `records.csv`, `events.json` and `report.md`.
- **`step5_build_rag_index.py`** builds and saves the index. **`ask.py`** is the question command line.
- **`evaluate_detection.py`**: empty-filter precision/recall at several thresholds (and a precision-recall curve), and counting accuracy.
- **`evaluate_classifier.py`**: accuracy, macro-F1, per-species F1, a confusion matrix, accuracy by day/night and partial/whole animal, and behaviour F1.
- **`evaluate_anomalies.py`**: we inject fake anomalies (a species moved to the wrong site, the wrong hour, a huge group) and measure how many the rules catch, plus false alarms on normal records. The test events are first subtracted from the priors, so they are not tested against themselves.
- **`evaluate_rag.py`**: retrieval **recall@k** and **MRR** on 30 hand-written questions (`rag_eval_questions.jsonl`), whether summaries keep all facts and cite sources, and question-answering accuracy.
- **`app/streamlit_app.py`** + **`app/theme.py`** + **`.streamlit/config.toml`** + `app/assets/` (photos): the demo app (pages, look and colours). You don't need to explain these line by line.

---

## Concept map

| Concept | Where |
|---|---|
| Image loading, resizing, colour channels | `helpers.py` (`load_image`, `shrink_image`, `is_infrared`) |
| Edge detection (Laplacian) | `helpers.py` `sharpness` |
| Object detection (YOLO) | `step2_run_megadetector.py`, `pipeline.detect` |
| Image classification with a CNN (ResNet) / Vision Transformer | `step4_train_classifier.py` `MODELS`, `SpeciesBehaviourNet` |
| Transfer learning from ImageNet | `step4_train_classifier.py` |
| Data augmentation, normalisation | `train_transforms`, `test_transforms` |
| Multi-task, multi-label learning, soft labels | `species_head` + `behaviour_head`, `behaviour_loss` |
| Class imbalance (class weights, macro-F1), weighted sampling of night crops | `step4_train_classifier.main` |
| Test-time augmentation | `pipeline.classify` |
| Evaluation: precision/recall, F1, confusion matrix | `evaluate_*.py` |
| Tokenization, stemming | `rag.tokenize_and_stem`, `question_answering.stems` |
| TF-IDF, bag of words | `rag.make_tfidf_vectors` |
| Word / sentence embeddings (BERT-style transformer) | `rag.load_embedding_model` |
| Cosine similarity, information retrieval | `rag.search`, `evaluate_rag.py` (recall@k, MRR) |
| Retrieval-Augmented Generation | `rag.py` + `summary.rag_summary` |
| Text generation: templates, extractive summarisation, LLM | `summary.py` |
| Prompt engineering, hallucination check | `SUMMARY_PROMPT`, `QA_PROMPT`, `check_llm_text`, `keeps_the_facts` |
| Text classification (intent) | `question_answering.INTENT_PATTERNS` |
| Named-entity recognition (gazetteer), information extraction | `question_answering.find_species`, `understand_question` |
| Question answering over structured data | `question_answering.answer_question` |
| Rule-based anomaly detection with statistics | `anomaly_rules.py`, `step1.build_priors` |

---

## Online demo (Streamlit Community Cloud)

GitHub holds the **code**. The trained **weights** are attached to the [v1.0 release](https://github.com/divyanshis654/wildlens/releases/tag/v1.0), because model files do not belong in git. On its first start the app (`app/cloud_setup.py`) downloads the weights and MegaDetector, and builds the RAG index from `corpus/`. Anyone who clones this repo gets the same behaviour, so nobody has to train a model to try it.

**Release files** (names must match exactly): `resnet50.pt`, `vit_small.pt`, `efficientnet_b0.pt` (each is that model's `runs/<model>/best.pt`, renamed) and `priors.json` (from `data/`).

**Deploy:** on [share.streamlit.io](https://share.streamlit.io) choose *Create app*, then repository `divyanshis654/wildlens`, branch `main`, file `app/streamlit_app.py`, and Python 3.12 under *Advanced settings*. Packages come from `app/requirements.txt`. Every push to `main` updates the app.

**Differences from the local app:** the local LLM switch and the path boxes are hidden, because the free server has about 2.7 GB of memory and is open to everyone. Summaries use the RAG passages and the template. The app sleeps after 12 hours without visitors; opening the link wakes it up.

---

## Demo app on a Mac (Streamlit)

Four pages, picked in the top bar:
- **Analyse**: upload a frame, or click one of the 8 real Snapshot Serengeti sample frames → boxes on the photo (green animal, red person, blue vehicle), species + confidence, count, behaviour, day/night/infrared, image quality, threat level, anomaly flags, a cited conservation summary and the JSON record. Every analysed frame is added to the records, so you can then ask about it.
- **Survey**: many frames (or `records.jsonl`) → dashboard: empty-frame share, capture events, individuals per species (threatened in amber), time of day, threat levels, flags, table, Markdown report and downloads.
- **Ask the records**: "Your photos" answers questions about the analysed frames (how many, where, when, people, unusual sightings) with the evidence; "Field guide" shows the RAG search over `corpus/`.
- **Models & results**: the PARAM Shavak numbers and the ResNet-50 / ViT / EfficientNet comparison (reads `runs/` when present).

The classifier is chosen in the sidebar from every `runs/<model>/best.pt` it finds. Look: `.streamlit/config.toml` and `app/theme.py`. Photos in `app/assets/` are Snapshot Serengeti camera-trap frames (LILA BC, CDLA-Permissive licence); the sample frames are from season 1, so some may have been in training: use your own frame for a fair test.

**1. Install (once, in the project folder):**
```bash
cd ~/wildlens                      # wherever you unzipped it
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps megadetector==10.0.29 ultralytics-yolov5==0.1.1
```

**2. Copy the trained weights and data from PARAM Shavak** (on the campus network or VPN; only the small files, not `last.pt`):
```bash
mkdir -p runs data outputs
rsync -avm --include='*/' --include='best.pt' --include='history.csv' --include='*/eval_*/*' \
      --include='model_comparison.csv' --exclude='*' \
      YOUR_LOGIN@SHAVAK_ADDRESS:~/wildlens/runs/ runs/
scp YOUR_LOGIN@SHAVAK_ADDRESS:~/wildlens/data/priors.json data/
scp -r YOUR_LOGIN@SHAVAK_ADDRESS:~/wildlens/data/rag_index data/
scp -r YOUR_LOGIN@SHAVAK_ADDRESS:~/wildlens/outputs/full_run outputs/      # records.jsonl for Survey / Ask
```
If your Shavak folders differ, check with `ssh YOUR_LOGIN@SHAVAK_ADDRESS 'ls ~/wildlens ~/wildlens/runs'`.

**3. Run it** (from the project folder, so the theme in `.streamlit/config.toml` is used):
```bash
source .venv/bin/activate
streamlit run app/streamlit_app.py
```
It opens at http://localhost:8501. The first photo takes longer because MegaDetector (~280 MB) downloads once. For the viva, load `outputs/full_run/records.jsonl` on the Survey page to show a full dashboard without processing thousands of photos. "Local LLM for summaries" in the sidebar uses Qwen2.5-0.5B (downloads ~1 GB the first time; leave it off for speed).

---

## Full-scale run on PARAM Shavak (SLURM)
PARAM Shavak runs long jobs through **SLURM**, a job scheduler: you describe the job (CPUs, RAM, time limit) in a script, submit it to the `gpu` queue, and SLURM runs it when there is room.

```
# on your laptop
scp wildlens.zip YOUR_LOGIN@SHAVAK_ADDRESS:~
ssh YOUR_LOGIN@SHAVAK_ADDRESS
# on PARAM Shavak
unzip -o wildlens.zip && cd wildlens
bash slurm/setup_paramshavak.sh       # once, ~15 min: Python env (PyTorch cu128) + all models
sbatch slurm/wildlens_full.sbatch     # the full run, in 12-hour parts (QOS 'student')
squeue -u $USER                       # is it running?
tail -f wildlens_<jobid>.out          # watch it
```

**Or do it all from Jupyter:** after the setup, run `source ~/wl_env/bin/activate; jupyter lab --no-browser --port 8907` on PARAM Shavak, then `ssh -N -L 8907:localhost:8907 YOUR_LOGIN@SHAVAK_ADDRESS` on your laptop, open the printed link and run `notebooks/wildlens_paramshavak.ipynb` with Run All. It submits the job, waits for it and shows the results.

The job uses seasons 1–6 and up to 2,500 training sequences per species, with 800 px photos. After cropping, `free_disk_space.py` deletes the training photos, so the project stays under the 20 GB quota. The job asks for the student QOS limits: 8 CPUs, 32 GB RAM, 1 GPU and 12 hours. SLURM chooses the GPU. Outside SLURM (the notebook's "here" mode), `pick_gpu.py` picks the GPU with the most free memory (read from `nvidia-smi`) and waits if neither has enough. Training uses mixed precision (bfloat16), so it fits in about 8 GB. A student job may run at most 12 hours, so the run goes in parts: each part queues the next one, which starts only if the part stops early (time limit or crash) and continues where it stopped. Training saves `last.pt` after every epoch and resumes from it. To stop everything: `scancel -n wildlens`.

**CNN vs Transformer comparison:** after the full run, `sbatch slurm/compare_models.sbatch` trains ViT-small and EfficientNet-B0 on the same crops (about 1–2 hours) and `compare_models.py` prints one table with accuracy, macro-F1, night / infrared / small-box accuracy and speed for every model (also saved as `runs/model_comparison.csv`).

Bring the results to your laptop with `scp YOUR_LOGIN@SHAVAK_ADDRESS:~/wildlens/results_for_laptop.zip .` (the notebook makes this zip).

## Limitations (say these in the viva)
- Labels are per **burst of photos**, not per box, so training uses only single-species photos, and counting is compared with the volunteer count.
- **Human photos are removed** from the public Serengeti copy, so the person/vehicle threat rules can't be measured on real data. They are tested with injected cases only.
- Behaviour labels are volunteer votes and are noisy; "eating" exists only for seasons 1–6.
- The priors come from Serengeti, so the anomaly rules don't transfer to WCS sites without new priors.
- A 1.5B LLM can make mistakes; that is why counts come from code and every LLM output passes the fact check.

## Week plan
1. Day 1–2: Colab steps 1–4 (small run), check crops and the confusion matrix.
2. Day 3: step 5–7 (RAG, pipeline, questions), the ResNet vs ViT comparison, TF-IDF vs embeddings.
3. Day 4: evaluations and the WCS test; collect the numbers and plots for the report.
4. Day 5: Streamlit demo, slides, practise explaining each file.
5. Later: full-size run on PARAM Shavak with `slurm/wildlens_full.sbatch`.

## Colab gotchas
- No GPU → `nvidia-smi: not found`. Pick the **T4** runtime before running anything.
- "cannot find wildlens.zip" → run cell 0 to upload it into `MyDrive/wildlens`.
- After a disconnect, run the Setup cell again. Downloads and MegaDetector resume where they stopped.
