FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY churn ./churn
COPY web ./web
COPY app.py .
USER 10001:10001
EXPOSE 8765
CMD ["python", "app.py", "--bind", "0.0.0.0"]
