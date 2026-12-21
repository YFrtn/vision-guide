#!/bin/bash
# Запуск помощника. Аргументы передаются в guide.py (например: ./run.sh --source video.mp4)
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
exec .venv/bin/python guide.py "$@"
