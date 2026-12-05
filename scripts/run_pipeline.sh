#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "No se encontró el entorno virtual en $PROJECT_DIR/.venv"
  echo "Ejecuta primero: ./scripts/setup_project.sh"
  exit 1
fi

echo "Ejecutando Party-M desde: $PROJECT_DIR"
# "$@" pasa las opciones a main.py, por ejemplo: ./scripts/run_pipeline.sh --sin-experimentos
".venv/bin/python" main.py "$@"
echo "Proceso terminado. Revisa outputs/ y data/processed/."
