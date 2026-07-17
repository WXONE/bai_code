# Recognition grounded Agent

The application treats the fusion recognizer as the visual perception layer. It converts one image into a ranked category distribution, retrieves matching source records, and asks an OpenAI compatible language model to produce a constrained response.

The included knowledge file is deliberately conservative. It contains operational category profiles rather than unsupported cultural symbolism. Add expert reviewed records and full citations before using the system for public cultural interpretation.

## Single image dry run

```bash
python src/agent.py \
  --image data/example.jpg \
  --checkpoint models/fusion_experiments/cross_attention/best_model.pt \
  --embedder-repo "$QWEN3_VL_EMBEDDING_REPO" \
  --embedder-path "$QWEN3_VL_EMBEDDING_PATH" \
  --dry-run \
  --output results/agent_example.json
```

The dry run performs recognition and writes the exact evidence, retrieved record identifiers, and prompt without calling a language model.

## Test from saved probabilities

Create a JSON file with `categories` and `probabilities`, then run the following command.

```bash
python src/agent.py --prediction-json prediction.json --dry-run
```

## Generate responses

The client accepts any OpenAI compatible chat endpoint.

```bash
export OPENAI_API_KEY=your_key
python src/agent.py \
  --prediction-json prediction.json \
  --base-url http://localhost:8000/v1 \
  --llm-model Qwen3-8B-Instruct \
  --output results/agent_response.json
```

## Controlled evaluation

The evaluation script selects confidence diverse samples within each category and prepares four conditions. These are direct visual language model input, category only evidence, probability evidence, and the grounded Agent.

```bash
python src/evaluate_agent.py --dry-run
```

Remove `--dry-run` to call the configured models and generate a blinded evaluator sheet. Add `--run-direct-recognition-all` to evaluate the direct visual language model on the complete test set.

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```
