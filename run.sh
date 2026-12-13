#!/usr/bin/env bash
set -e
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
pip install -q -r requirements.txt
python build_index.py
uvicorn app.main:app --host 127.0.0.1 --port 8000
