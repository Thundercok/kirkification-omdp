# The Kirkification Effect: OMDP Research Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Diffusers](https://img.shields.io/badge/Diffusers-0.28+-yellow.svg)](https://github.com/huggingface/diffusers)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Exploratory research codebase.** This project tests a hypothesis about meme-derived facial distortions in controlled image datasets and their possible effects on latent diffusion models. It provides data-generation, training, evaluation, and filtering code. It does not establish that this effect occurs in large-scale public training datasets.

## Research question

The working term **Organic Memetic Data Pollution (OMDP)** describes a proposed mechanism: meme-derived facial distortions paired with neutral captions may introduce a measurable distribution shift if enough such examples enter a training corpus.

The case study uses “Kirkification”-style images, where internal facial features are contracted toward the face center while much of the surrounding image remains unchanged. The pipeline creates controlled cohorts, mixes them at configured ratios, fine-tunes LoRA adapters, and evaluates generated portraits.

The mechanism is a hypothesis, not an established finding. Any explanation involving text conditioning or cross-attention remains speculative until directly tested. Interpret results within the limits of the selected images, models, metrics, and evaluation protocol.

## What is implemented

- Facial transformation and Poisson-blending pipeline.
- Facial Proportion Ratio (FPR) and Identity Leakage Score (ILS) metrics.
- Controlled dataset mixing across configured contamination ratios.
- Stable Diffusion 1.5 LoRA training and fixed-prompt evaluation.
- An FPR-based filtering experiment and result-plotting scripts.
- Synthetic-data smoke-test utilities.

The repository contains the experimental pipeline, but the tracked clean, poisoned, and reference-target data directories are empty placeholders. No benchmark result or successful end-to-end training run is claimed here.

## Metrics

### Facial Proportion Ratio (FPR)

The project defines FPR as the ratio between the convex-hull area of selected inner facial landmarks and the convex-hull area of a 36-landmark head contour. The inner-feature region uses 88 selected MediaPipe Face Mesh landmarks. These are project-defined measurements, not universal measures of facial morphology.

### Identity Leakage Score (ILS)

ILS is cosine similarity between a generated image's normalized 512-dimensional ArcFace embedding and a reference-identity centroid, using InsightFace's buffalo_l model. Its interpretation depends on face detection, reference-image coverage, and embedding behavior; it is not proof of identity memorization.

## Repository layout

~~~text
kirkification-omdp/
~~~text
kirkification-omdp/
├── config.yaml               # Master experimental hyperparameters & path configuration
├── pyproject.toml            # Package metadata, optional ML deps, and `omdp` CLI entry point
├── requirements.txt          # Full CLI + ML dependencies
├── run_pipeline.sh           # Thin shell wrapper forwarding legacy flags to `omdp`
├── data/                     # User-provided image cohorts; not bundled
│   ├── clean/                # Clean portrait images and benign .txt captions
│   ├── poisoned/             # Transformed ("Kirkified") images
│   ├── reference_target/     # Reference portraits for ArcFace comparison
│   ├── mixed/                # Controlled mixture splits across alpha tiers
│   └── sanitized/            # Filtered output from the FPR filtering experiment
├── checkpoints/              # Generated LoRA checkpoints
├── eval_outputs/             # Generated evaluation outputs
├── results/                  # Metrics and audit outputs
├── figures/                  # Generated plots
├── src/omdp/
│   ├── cli.py                # Unified Typer + Rich CLI (`omdp`) with lazy ML imports
│   ├── config.py             # Typed Pydantic v2 config schema & YAML validator
│   ├── logging.py            # Rich-integrated logging
│   ├── metrics.py            # FPR, ILS, and Clean-FID evaluators
│   ├── pipeline/
│   │   ├── synthesize.py     # Morphological face-shrinking & Poisson blending pipeline
│   │   ├── mix.py            # Controlled dataset contamination mixer with metadata.jsonl
│   │   ├── train.py          # HuggingFace Diffusers LoRA training wrapper
│   │   ├── evaluate.py       # Batch inference across neutral prompt banks and fixed seeds
│   │   ├── sanitize.py       # Outlier-rejection filtering experiment (mu - k*sigma)
│   │   └── plot.py           # Plotting scripts (dose-response, violin drift, visual grids)
│   └── utils/
│       ├── landmarks.py      # MediaPipe 468 landmark index constants
│       ├── common.py         # Filesystem, seed, and lazy device helpers
│       └── mock_data.py      # Synthetic facial generator for smoke testing
└── tests/                    # Pytest suite for CLI, config validation, and mixing logic
~~~

## Setup

Python 3.10 or newer is required. Dependencies include PyTorch, Hugging Face Diffusers/Transformers/Accelerate, PEFT, MediaPipe, InsightFace, ONNX Runtime, OpenCV, SciPy, and plotting/data libraries.

~~~bash
git clone https://github.com/Thundercok/kirkification-omdp.git
cd kirkification-omdp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

Install the CLI with the full ML stack and dev tools, or the lightweight CLI-only group declared in `pyproject.toml`:

~~~bash
# Full ML stack + dev tools
python -m pip install -e ".[ml,dev]"
# OR lightweight CLI-only install (status/config/mixing/tests)
python -m pip install -e ".[dev]"
~~~

Inspect the workspace and validate configuration:

~~~bash
omdp --help
omdp config validate
omdp status
~~~

The first real run may download model weights, including Stable Diffusion 1.5 and the configured InsightFace model. Check model licenses and access conditions before downloading.

## Data requirements

Provide the image cohorts expected by config.yaml:

- data/clean/: clean portrait images.
- data/reference_target/: reference portraits for identity-embedding comparison.
- data/poisoned/: generated transformed portraits; normally produced by Step 1.

The repository does not bundle these image datasets. Use images you have permission to process and keep identity-reference material private. The mixing stage creates controlled subsets; it does not reproduce a web-scale training corpus.

## Run

Start with the synthetic smoke-test path (no model or dataset downloads):

~~~bash
omdp smoke-test
# Or legacy wrapper:
./run_pipeline.sh --smoke-test
~~~

The smoke test generates synthetic portraits and exercises selected preprocessing, metric, mixing, evaluation, filtering, and plotting paths. It **does not run LoRA training**, so it does not validate the full training pipeline.

Run individual stages with:

All stages are exposed as subcommands on the unified `omdp` CLI (every command accepts `--config/-c`):

~~~bash
omdp synthesize --config config.yaml                                        # Step 1: Synthesize transformed portraits
omdp metrics data/clean --out-json results/clean_baseline.json              # Step 2: Compute baseline metrics
omdp mix --config config.yaml                                               # Step 3: Build controlled mixtures
omdp train --data-dir data/mixed/alpha_0.05 --output-dir checkpoints/lora_alpha_0.05  # Step 4: Train one LoRA adapter
omdp train --all-alphas                                                     # Step 4: Train all alpha splits
omdp eval --config config.yaml                                              # Step 5: Generate and evaluate portraits
omdp sanitize --input-dir data/mixed/alpha_0.10 --sanitized-dir data/sanitized --out-json results/sanitizer_audit.json  # Step 6: Apply FPR filtering
omdp plot --config config.yaml                                              # Step 7: Render figures
~~~

The full pipeline is available through `omdp run` (or legacy `./run_pipeline.sh --all`), and ranges can be run with `omdp run --from-step 1 --to-step 3`. It is not a quick validation command: it includes LoRA training and inference.

## Compute and cost profile

The configured experiment is not CPU-light:

- Five contamination ratios are defined: 0.0, 0.02, 0.05, 0.10, and 0.25.
- LoRA training uses Stable Diffusion 1.5 at 512×512, batch size 2, gradient accumulation 2, rank 16, and up to 800 training steps per trained condition.
- Evaluation uses five prompts, four samples per prompt, 30 inference steps, and five configured seeds.
- Model downloads, checkpoints, generated images, and intermediate datasets add disk and network costs.

A CUDA-capable GPU is the practical target for the full training workload. The configuration supports automatic device selection and can select MPS or CPU, but this does not make the full experiment inexpensive or guarantee every dependency/model path works on every backend. No VRAM minimum or wall-clock estimate is asserted here; measure on the target machine before launching all conditions.

Use one condition, fewer training steps, fewer prompts/seeds, or the smoke test when validating code. Record device, package versions, model revision, data manifest, configuration, seed, training steps, and runtime with every result.

## Interpretation and limitations

- A controlled synthetic mixture tests a mechanism under chosen conditions; it does not estimate prevalence in public training corpora.
- FPR and ILS are proxy metrics with detection and reference-set limitations.
- The filtering threshold is an experimental heuristic, not a validated safety defense.
- A successful smoke test is not evidence that LoRA training completed or that the research hypothesis was supported.
- This repository does not claim a peer-reviewed publication or preprint.

For reproducibility, report the exact commit, configuration, data manifest, model identifiers/revisions, hardware, and evaluation outputs.

## Citation

If you reference this implementation, cite the repository and include the exact commit hash used:

~~~bibtex
@software{omdp_research_pipeline,
  title = {The Kirkification Effect: OMDP Research Pipeline},
  year = {2026},
  url = {https://github.com/Thundercok/kirkification-omdp}
}
~~~

## License

MIT. See LICENSE.
