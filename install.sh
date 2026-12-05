#!/bin/bash
set -e

echo "Creating virtual environment..."
python3 -m venv skin
source skin/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing project (editable) with dev + notebook extras..."
pip install -e ".[dev,notebook]"

echo ""
echo "Done. Activate the environment with:"
echo "  source skin/bin/activate"
echo ""
echo "Then download the dataset:"
echo "  make download"
echo "  make prepare"
echo "  make train"
