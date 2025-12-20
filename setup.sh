#!/bin/bash
set -e

# SAM Audio Setup Script for Mac (M1/M2/M3)
# This script sets up a Python 3.12 environment using uv, applies necessary Mac-specific fixes
# for dependencies (stubbing xformers and decord), and installs requirements.

echo "🚀 Starting SAM Audio Setup..."

# 1. Initialize Python 3.12 Environment
echo "🐍 Creating virtual environment (Python 3.12)..."
uv venv --python 3.12

# 2. Create Dependency Stubs (Mac Fix)
# Recent versions of decord and xformers have installation issues on Mac. 
# We create stub packages so pip is satisfied, while our sample.py handles the logic patching.
echo "🔧 Creating dependency stubs for Mac compatibility..."
mkdir -p lib_fix/decord lib_fix/xformers
echo "from setuptools import setup; setup(name='decord', version='0.6.0')" > lib_fix/decord/setup.py
echo "from setuptools import setup; setup(name='xformers', version='0.0.22')" > lib_fix/xformers/setup.py

# 3. Install Dependencies
echo "📦 Installing dependencies..."
# Install stubs first
uv pip install lib_fix/decord lib_fix/xformers

# Install main requirements
uv pip install -r requirements.txt

echo "✅ Setup complete!"
echo "To run the sample, use: uv run sample.py"
