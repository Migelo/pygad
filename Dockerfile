FROM python:3.12-slim-bookworm

LABEL maintainer="Miha Cernetic <cernetic@mpa-garching.mpg.de>"

# The enviroment variable ensures that the python output is set straight
# to the terminal without buffering it first
ENV PYTHONUNBUFFERED=1

# GSL + a C++ compiler for the C++ part of pygad (CMake is fetched by pip),
# git for the setuptools-scm version, curl for the health check.
RUN set -ex && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
    libgsl-dev g++ git curl && \
    rm -rf /var/lib/apt/lists/*

COPY . /data/pygad
WORKDIR "/data/pygad"

# QuickStart.ipynb (repository root) reads the test snapshots from
# pygad/snaps/, which pygad downloads on first import.
RUN set -ex && \
    pip install --no-cache-dir -e . && \
    pip install --no-cache-dir jupyter && \
    echo "SUCCESS: done installing pygad and jupyter."

HEALTHCHECK --interval=1m --timeout=3s \
CMD curl --fail http://localhost:1337 || exit 1

CMD ["jupyter", "notebook", "--ip=*", "--port=1337", "--no-browser", "--NotebookApp.token=", "--NotebookApp.password="]

# Expose the port of the Docker container
EXPOSE 1337
