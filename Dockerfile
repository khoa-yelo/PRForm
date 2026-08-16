FROM mambaorg/micromamba:1.5.10

WORKDIR /app

COPY --chown=$MAMBA_USER:$MAMBA_USER environment-web.yml requirements-web.txt /app/
RUN micromamba install -y -n base -f /app/environment-web.yml && micromamba clean --all --yes
RUN micromamba run -n base pip install --no-cache-dir -r /app/requirements-web.txt

COPY --chown=$MAMBA_USER:$MAMBA_USER . /app
# The bundled PRForm calibrator was serialized with scikit-learn 1.8.0.
RUN micromamba run -n base pip install --no-cache-dir --no-deps "scikit-learn==1.8.0"

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

EXPOSE 8000
CMD ["micromamba", "run", "-n", "base", "uvicorn", "prform_web.main:app", "--host", "0.0.0.0", "--port", "8000"]
