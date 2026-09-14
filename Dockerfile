FROM mambaorg/micromamba:1.5.10

WORKDIR /app

COPY --chown=$MAMBA_USER:$MAMBA_USER environment-web.yml requirements-web.txt /app/
RUN micromamba install -y -n base --strict-channel-priority -f /app/environment-web.yml && micromamba clean --all --yes
# Verify the installed application starts before publishing the image.
RUN micromamba run -n base prokka --version
RUN micromamba run -n base pip install --no-cache-dir -r /app/requirements-web.txt

# GNU Parallel's pipe mode invokes ps; the minimal base image omits it.
USER root
RUN apt-get update && apt-get install -y --no-install-recommends procps && rm -rf /var/lib/apt/lists/*
USER $MAMBA_USER
# Parallel's generated pipe-job launcher reads SHELL in non-login workers.
ENV SHELL=/bin/bash

COPY --chown=$MAMBA_USER:$MAMBA_USER prform_web/ /app/prform_web/
COPY --chown=$MAMBA_USER:$MAMBA_USER annotations/ /app/annotations/

# Version checks alone do not exercise Parallel's subprocess dependencies.
RUN micromamba run -n base python -m prform_web.runtime_check

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

EXPOSE 8000
CMD ["micromamba", "run", "-n", "base", "uvicorn", "prform_web.main:app", "--host", "0.0.0.0", "--port", "8000"]
