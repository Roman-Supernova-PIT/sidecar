# Download the real/bogus CNN model ensemble ONCE per system, before launching jobs.
#
# Pipeline jobs only read the models from photometry.sidecar.real_bogus.model_dir_3ch
# (default ${system.paths.dev_storage}/sidecar/real_bogus_3ch_models) and never download
# them, so many jobs can share one copy.
#
# Run this on a node with network access, inside the container, e.g.
#   export HF_TOKEN=...   # the Hugging Face repository is private
#   cd ${HOME}/snpit/packages
#   bash environment/smdc-apptainer-mwv-dev.sh /home/sidecar/examples/smdc/fetch_real_bogus_models.sh
#
# Families already downloaded are skipped, so it is safe to run again.

cd /home/snappl; pip install -e .
cd /home/sfft; pip install -e . --no-deps
cd /home/sidecar; pip install -e . --no-deps
cd /home

# The 3-channel (science, template, diff) Real-Bogus-3ch ensemble (the default).
python -m sidecar.classifier --download-models
# Optional: the older difference-image ensemble, used with
# photometry.sidecar.real_bogus.model: diff
# python -m sidecar.classifier --download-models --model-type diff
