# Structure Guided Fusion for Bai Furniture Pattern Recognition

This repository contains the research code for small sample recognition of Bai furniture decorative patterns. The proposed pipeline combines frozen layer 24 visual tokens from Qwen3 VL Embedding with aligned edge orientation, local binary pattern, and gray level cooccurrence descriptors. It compares deep only learning, global concatenation, structure guided gating, and local cross attention. A recognition grounded Agent is included as a downstream application.

## Repository contents

- `src/preprocess.py` prepares BaiFDP and creates the fixed stratified split.
- `src/fusion_features.py` extracts aligned visual and handcrafted token grids.
- `src/fusion_models.py` defines the four recognition models.
- `src/train_fusion.py` trains and evaluates the recognition models.
- `src/agent.py` builds recognition evidence, retrieves reviewed records, and calls an OpenAI compatible language model.
- `src/evaluate_agent.py` prepares the four condition Agent evaluation.
- `knowledge/` contains conservative starter records that must be expanded through source and expert review.

Legacy exploratory scripts, generated model files, journal templates, and the image dataset are intentionally excluded from this software repository.

## Data

BaiFDP is publicly available at https://github.com/WXONE/bai_data.

Clone the dataset into the default location.

```bash
git clone https://github.com/WXONE/bai_data.git dataset/original
```

The preprocessing script expects the six public directory names supplied by that repository.

## Environment

Python 3.10 or newer and a CUDA capable environment are recommended. Install the local dependencies with the following command.

```bash
python -m pip install -r requirements.txt
```

Clone and configure the official Qwen3 VL Embedding repository, then download the Qwen3 VL Embedding 8B weights by following its installation instructions.

```bash
git clone https://github.com/QwenLM/Qwen3-VL-Embedding.git external/Qwen3-VL-Embedding
```

Set the source and model locations before running feature extraction.

```bash
export QWEN3_VL_EMBEDDING_REPO=/absolute/path/to/Qwen3-VL-Embedding
export QWEN3_VL_EMBEDDING_PATH=/absolute/path/to/Qwen3-VL-Embedding-8B
```

## Reproduce the recognition pipeline

```bash
python src/preprocess.py --data-dir dataset/original

python src/fusion_features.py \
  --qwen-repo "$QWEN3_VL_EMBEDDING_REPO" \
  --model-path "$QWEN3_VL_EMBEDDING_PATH" \
  --grid-size 8 \
  --max-pixels 3686400

python src/train_fusion.py \
  --models deep_only global_concat gated cross_attention \
  --model-dim 128 \
  --heads 4 \
  --seed 42
```

Generated splits, tokens, checkpoints, predictions, and reports are written under `models/` and are not committed.

## Recognition grounded Agent

The Agent uses classifier probabilities as visual evidence and retrieves category relevant records before language generation. The starter knowledge store contains operational visual constraints rather than unsupported cultural symbolism.

```bash
python src/agent.py \
  --prediction-json prediction.json \
  --dry-run

python src/evaluate_agent.py --dry-run
```

See `AGENT_README.md` for language model configuration and evaluation details.

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

## License

The software in this repository is released under the MIT License. The BaiFDP image dataset is distributed separately through its own repository and is not covered by this software license.
