FROM mambaorg/micromamba:1.5.10

WORKDIR /app

COPY --chown=$MAMBA_USER:$MAMBA_USER environment-web.yml requirements-web.txt /app/
RUN micromamba install -y -n base -f /app/environment-web.yml && micromamba clean --all --yes
RUN micromamba run -n base pip install --no-cache-dir -r /app/requirements-web.txt

COPY --chown=$MAMBA_USER:$MAMBA_USER . /app
RUN micromamba run -n base pip install --no-cache-dir /app/prform_pkg

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

EXPOSE 8000
CMD ["micromamba", "run", "-n", "base", "uvicorn", "prform_web.main:app", "--host", "0.0.0.0", "--port", "8000"]
