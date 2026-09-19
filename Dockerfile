FROM python:alpine

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
RUN python -m nltk.downloader stopwords punkt

COPY . /app

ENTRYPOINT ["python", "main.py"]