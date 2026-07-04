#!/usr/bin/env bash
# Download DIV2K (train + val HR) and the stock Real-ESRGAN x4plus weights.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data weights

if [ ! -d data/DIV2K_train_HR ]; then
    echo "Downloading DIV2K train HR (~3.5 GB)..."
    wget -c -P data https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
    unzip -q data/DIV2K_train_HR.zip -d data && rm data/DIV2K_train_HR.zip
fi

if [ ! -d data/DIV2K_valid_HR ]; then
    echo "Downloading DIV2K valid HR (~450 MB)..."
    wget -c -P data https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip
    unzip -q data/DIV2K_valid_HR.zip -d data && rm data/DIV2K_valid_HR.zip
fi

if [ ! -f weights/RealESRGAN_x4plus.pth ]; then
    echo "Downloading stock RealESRGAN_x4plus weights (~64 MB)..."
    wget -c -P weights \
        https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
fi

echo "Done. data/DIV2K_train_HR, data/DIV2K_valid_HR, weights/RealESRGAN_x4plus.pth"
