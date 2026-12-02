#!/bin/bash

python3.12 -m venv venv --prompt "cweb-runs"

source venv/bin/activate

pip install -U 'jax[cuda12]'
pip install -r ./cweb/requirements.txt
pip install -e ./cweb/ --config-setting editable_mode=compat