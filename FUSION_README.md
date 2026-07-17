# Spatial Fusion Experiments

This extension preserves the original pipeline and adds two levels of dynamic
fusion for the revised paper. It does not overwrite `train.py`, `experiment.py`,
or the existing model files.

## Experimental order

1. `deep_only`: a linear probe over mean-pooled layer-24 Qwen visual tokens.
2. `global_concat`: static concatenation after pooling both branches.
3. `gated`: aligned handcrafted tokens generate feature-wise gates for visual tokens.
4. `cross_attention`: visual queries attend to local structural-textural tokens.

The existing RBF-SVM hybrid result in the manuscript remains the classical
global-concatenation baseline. `global_concat` is an additional neural baseline
that controls for classifier family when comparing the two trainable fusion
modules.

## Local token construction

`fusion_features.py` extracts the Qwen3-VL layer-24 deepstack token map and
adaptively pools it to an 8x8 grid. The same image is divided into an 8x8 grid,
and every cell produces a 25-dimensional handcrafted token:

- eight edge-orientation histogram bins and mean edge magnitude;
- ten rotation-invariant uniform LBP bins;
- six GLCM statistics averaged across four directions.

This alignment is required for meaningful gating and cross-attention. Applying
attention to two single global vectors would mathematically degenerate.

## Usage

Run in the existing Linux/PyTorch/Qwen environment:

```bash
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

Outputs are written under `models/fusion_experiments/`. Each model receives a
checkpoint, validation history, test predictions, probabilities, confusion
matrix, and classification report.

## Evaluation rules

- Do not select architecture or hyperparameters using test performance.
- Use validation macro-F1 for early stopping and selection.
- Keep the fixed split for comparison with the existing paper, but add repeated
  seeds or grouped cross-validation before making a robustness claim.
- Compare paired test predictions with the existing deep-only and RBF-SVM hybrid
  baselines.
- Treat attention maps as diagnostic visualisations, not causal explanations.
