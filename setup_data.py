import os
import urllib.request
import zipfile
import shutil

url = "https://github.com/zhixuhao/unet/archive/refs/heads/master.zip"
zip_path = "unet-master.zip"

def download_data():
    if os.path.exists("data/membrane"):
        print("Data already exists.")
        return

    print("Downloading membrane dataset from original U-Net repository...")
    urllib.request.urlretrieve(url, zip_path)

    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("temp_unet")

    print("Moving data folder...")
    # The zip contains a folder named 'unet-master', inside which is 'data'
    if os.path.exists("data"):
        print("A data folder exists but membrane was not found. Merging.")
        shutil.copytree("temp_unet/unet-master/data/membrane", "data/membrane")
    else:
        os.rename("temp_unet/unet-master/data", "data")

    print("Cleaning up temporary files...")
    os.remove(zip_path)
    shutil.rmtree("temp_unet")

    print("Data downloaded and extracted successfully.")

if __name__ == "__main__":
    download_data()
