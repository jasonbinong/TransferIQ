FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.168.5 uvicorn==0.58.0
COPY predict_api.py shap.json ./
USER 10001
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health',timeout=3)"
CMD ["python","-m","uvicorn","predict_api:app","--host","0.0.0.0","--port","8000"]
