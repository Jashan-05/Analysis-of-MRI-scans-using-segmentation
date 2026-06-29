import json

def read_file(path):
    with open(path, 'r') as f:
        return f.read()

def make_cell(source_code, is_markdown=False):
    cell = {
        "cell_type": "markdown" if is_markdown else "code",
        "metadata": {},
        "source": [line + '\n' for line in source_code.split('\n')]
    }
    if not is_markdown:
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell

cells = []

# Title
cells.append(make_cell("# MRI Segmentation Model Training in Colab\nRun the cells below sequentially to prepare the environment, define the codebase, and train the model.", is_markdown=True))

# 1. Setup Data
cells.append(make_cell("""# 1. Download the Membrane Dataset
!wget -q https://github.com/zhixuhao/unet/archive/refs/heads/master.zip
!unzip -q master.zip
!mv unet-master/data .
!rm -rf master.zip unet-master
print("Dataset downloaded successfully!")"""))

# 2. Fix the typo in model.py and write it
model_code = read_file("model.py")
# Fix the typo in the import statement
model_code = model_code.replace("from keras.optimizers import *ou", "from keras.optimizers import *")
cells.append(make_cell("%%writefile model.py\n" + model_code))

# 3. Write data.py
data_code = read_file("data.py")
cells.append(make_cell("%%writefile data.py\n" + data_code))

# 4. Train model
train_code = read_file("main.py")
cells.append(make_cell(train_code))

# 5. Download weights instruction
cells.append(make_cell("""# 5. Download the trained model weights
from google.colab import files
if os.path.exists('unet_membrane.keras'):
    files.download('unet_membrane.keras')
else:
    print("Model weights not found. Training might have failed.")"""))

nb = {
 "cells": cells,
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 0
}

with open("Colab_Training.ipynb", "w") as f:
    json.dump(nb, f, indent=2)

print("Generated Colab_Training.ipynb successfully.")
