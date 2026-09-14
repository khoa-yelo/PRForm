FROM mambaorg/micromamba:1.5.10

WORKDIR /app

COPY --chown=$MAMBA_USER:$MAMBA_USER environment-web.yml requirements-web.txt /app/
RUN micromamba install -y -n base --strict-channel-priority -f /app/environment-web.yml && micromamba clean --all --yes
# Verify the installed application starts before publishing the image.
RUN micromamba run -n base prokka --version
# The EC2 worker uses a CPU. Constrain the later PRForm install so pip cannot
# replace the CPU wheel with the much larger CUDA dependency stack.
COPY --chown=$MAMBA_USER:$MAMBA_USER requirements-cpu.txt /app/
RUN micromamba run -n base pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -r /app/requirements-cpu.txt \
    && micromamba run -n base pip install --no-cache-dir -r /app/requirements-web.txt -c /app/requirements-cpu.txt \
    && micromamba run -n base pip check \
    && micromamba run -n base python -c "import torch; assert torch.version.cuda is None, 'CPU-only PyTorch required'; assert torch.ones(2, 2).sum().item() == 4; print('CPU-only PyTorch verified:', torch.__version__)"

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
