#!/bin/bash

module --force purge
module load languages/python/3.14

python3.14 -m venv venv --prompt "cweb-runs"

source venv/bin/activate

pip install -r ./cweb/requirements.txt
pip install -e ./cweb/ --config-setting editable_mode=compat