# Running `rg3d-benchmark` on Kaggle (T4 x2)

## 1. Clone Repository & Install Dependencies
```bash
!git clone https://github.com/<your-org>/rg3d-benchmark.git
%cd rg3d-benchmark
!pip install -q -r requirements.txt matplotlib
```

## 2. Install Ollama & Pull `qwen2.5:7b` (`Q4_K_M`)
```bash
!curl -fsSL https://ollama.com/install.sh | sh
!nohup ollama serve > /tmp/ollama.log 2>&1 &
!sleep 5
!ollama pull qwen2.5:7b-instruct-q4_K_M
```

## 3. Configure `num_ctx` (`4096` or `8192`)
```python
import yaml
from pathlib import Path

cfg_path = Path("configs/default.yaml")
cfg = yaml.safe_load(cfg_path.read_text())
cfg["ollama_model"] = "qwen2.5:7b-instruct-q4_K_M"
cfg["num_ctx"] = 4096
cfg_path.write_text(yaml.safe_dump(cfg))
```

## 4. Run Benchmark (with Checkpointing) & Ablations
```bash
!python -m src.eval.run_benchmark --backend ollama --data-dir data/processed/toy_corpus --resume
!python -m src.eval.run_ablations --backend ollama
!python -m src.eval.analyze_breakeven
```

## 5. Save Outputs to `/kaggle/working/`
```bash
!mkdir -p /kaggle/working/rg3d_results
!cp -r results/* /kaggle/working/rg3d_results/
```
