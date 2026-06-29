#!/bin/bash
source ~/ml/bin/activate

# 1. Download data if it doesn't exist
echo "Checking and setting up data..."
python setup_data.py

# 2. Train the model
echo "Training the U-Net model..."
# main.py does the training and saves unet_membrane.keras
python main.py

echo "Training complete! Model weights saved to unet_membrane.keras."
echo "You can now run the UI by executing: bash run.sh"
