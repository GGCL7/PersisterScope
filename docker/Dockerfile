FROM python:3.11-slim

LABEL maintainer="Tencent AI for Life Sciences Lab & The University of Hong Kong"
LABEL description="PersisterScope: Identifiability-aware learning, polyhedral certification and two-step experimental design"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace/PersisterScope

COPY pyproject.toml setup.py requirements.txt README.md LICENSE ./
COPY persisterscope ./persisterscope
COPY examples ./examples
COPY tests ./tests

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[dev]"

CMD ["persisterscope", "--help"]
