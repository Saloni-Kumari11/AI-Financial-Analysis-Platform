# Setup Guide

## 1. Python environment

```bash
cd project_template
python3 -m venv .venv
source .venv/bin/activate         # macOS / Linux
# .venv\Scripts\activate          # Windows

pip install --upgrade pip
pip install -r requirements.txt
```

> **Java:** PySpark needs a JDK (8, 11 or 17 work). Verify with `java -version`.
> Install on Ubuntu: `sudo apt install -y openjdk-17-jre-headless`.

## 2. Ollama (LLM backend)

```bash
docker pull ollama/ollama
docker run -d --name ollama -p 11434:11434 \
    -v ollama_data:/root/.ollama ollama/ollama
docker exec -it ollama ollama pull llama3.2
```

Sanity check:

```bash
curl http://localhost:11434/api/generate \
  -d '{"model":"llama3.2","prompt":"Hello","stream":false}'
```

## 3. Run the pipeline

```bash
# End-to-end
python main.py --all

# Or step-by-step
python main.py
```

## 4. Launch the apps

```bash
streamlit run dashboard/dashboard_app.py
streamlit run chatbot/ai_prediction_chatbot.py
```

## 5. Run tests

```bash
pytest tests/test_pipeline.py -v
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `JAVA_HOME not set` | Install OpenJDK and `export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))` |
| `ollama connection refused` | `docker start ollama` and check `docker logs ollama` |
| `StackOverflowError` in Spark | The forecaster already batches lag features; keep `spark.driver.memory` ≥ 4g |
| `Database is locked` | Don't open the SQLite file in another tool while writing |
| Matplotlib backend errors | We force `Agg`; if running interactively, switch to `TkAgg` |
