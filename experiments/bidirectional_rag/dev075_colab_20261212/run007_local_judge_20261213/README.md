# Dev075 RAGAS evaluation with a local open model

This run scores the existing FTR-001–FTR-075 A/B/C/E generation outputs. It does not rerun retrieval or generation. The judge is the 12.2B Mistral NeMo Instruct model served locally by Ollama in Colab; it is not GPT-6 Luna and is not Qwen3-8B. RAGAS is pinned to the latest version verified for this run, 0.4.4. Answer relevancy and correctness use a local sentence-transformer embedding model so the evaluation does not call OpenAI.

## Files

- `run_config.json`: model, metrics, input scope, repeatability, and output paths.
- Driver: [`../run006/run_dev075_ragas.py`](../run006/run_dev075_ragas.py), with the `FTR_RAGAS_JUDGE_BACKEND=ollama` configuration.
- `validate_ragas_outputs.py`: checks full 300-row coverage, metadata, errors, repeatability, and paired summaries after the run is downloaded.
- Live Colab output: `/content/ftr-rag/runs/20261213T1630_colab_dev075_ragas_mistral_nemo_full002/ragas/`.

The run is resumable from its append-only per-question-condition score file if the Colab runtime expires. Do not count smoke folders as experiment scores. The report must distinguish all-75 development quality comparisons from strict-gold analyses: only FTR-009 currently qualifies for strict-only and strict-plus-acceptable complete-gold scope (n=1), which is too small for inferential or generalizable conclusions.

This is an automatic model-judge analysis, not expert adjudication, clinical validation, or an assessment of citation safety or abstention behavior. The use of a different local judge and a local embedding model means results are not directly comparable to a GPT-6 Luna / OpenAI-embedding evaluation.
