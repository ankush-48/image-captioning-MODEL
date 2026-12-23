FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 KERAS_HOME=/opt/keras
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Fetch the DenseNet201 weights at build time, not on the first start.
RUN python -c "from tensorflow.keras.applications import DenseNet201; DenseNet201()"

COPY app.py cnn_lstm_final.h5 cnn_tokenizer.pkl ./
COPY captioner captioner
COPY templates templates
COPY static static

RUN useradd --no-create-home app && chmod -R a+rX /opt/keras
USER app
EXPOSE 5000
HEALTHCHECK --start-period=90s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health')"
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "120", "app:create_app()"]
