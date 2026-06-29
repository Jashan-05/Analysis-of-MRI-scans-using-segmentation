#!/bin/bash
source ~/ml/bin/activate
pip install flask werkzeug opencv-python-headless scikit-image
python app.py
