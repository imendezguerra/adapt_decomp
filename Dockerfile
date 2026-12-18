# syntax=docker/dockerfile:1
FROM mambaorg/micromamba:2.5-debian12-slim AS runtime
ENV PATH=/opt/conda/bin:$PATH

# Environment: slow, changes rarely
COPY environment.runtime.yaml /tmp/env.yaml
RUN micromamba install -y -n base -f /tmp/env.yaml && micromamba clean --all --yes

# Package: fast, changes often
COPY dist/*.whl /tmp/dist/
RUN pip install --no-deps --no-cache-dir /tmp/dist/*.whl

WORKDIR /work
ENTRYPOINT ["adapt-decomp"]
CMD ["--help"]