# Judge verdicts of the paper

The ProactiveVideoQA judge samples (temperature 0.6), so scoring the same predictions twice can give two scores. These files hold the verdicts of the paper's judge, so that the paper's scores can be replayed. There is one file per split, `pvqa_<web,ego,tv,vad>.jsonl`, with lines of `{"key", "content"}`.

- **Content**: the verdicts of the Table 1 ProactiveVideoQA runs of the 7 MIRAGE models (64 new tokens), merged over the models. A key is the hash of the request (see `eval/score/judge.py`), so any model whose prediction produces the same request finds its verdict. When two runs judged a request differently (115 of 27k), the file keeps the first verdict read.
- **Judge**: Qwen3-32B (`Qwen/Qwen3-32B`) served with vLLM, thinking off, with the sampling of the model's `generation_config.json`.
- **Replay**: the default `--judge_model` is `Qwen/Qwen3-32B`, so scoring replays the file:

      python -m eval.score pvqa_web <predictions> --data_dir <dir>

  Requests that are not in the file are sent to OpenRouter as `qwen/qwen3-32b` (key in `OPENROUTER_API_KEY`), and cached under the key of `Qwen/Qwen3-32B`. A fresh judge can differ from the paper by about 1 point per split.
