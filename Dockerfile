FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY evaluate.py report.py run_history.py score_summaries.py slack_alert.py ./
COPY prompts/ prompts/
COPY data/ data/
ENTRYPOINT ["python", "evaluate.py"]
