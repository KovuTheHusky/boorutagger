FROM python:3.14-alpine

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

RUN printf '#!/bin/sh\nexec python /app/main.py refresh "$@"\n' > /usr/local/bin/refresh \
    && chmod +x /usr/local/bin/refresh \
    && adduser -D -u 1000 appuser
USER appuser

CMD ["python", "main.py"]
