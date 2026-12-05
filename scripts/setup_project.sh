#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

# Si el entorno virtual no existe, se crea aquí mismo.
if [[ ! -x ".venv/bin/python" ]]; then
  echo "Creando el entorno virtual en $PROJECT_DIR/.venv ..."
  python3 -m venv .venv
fi

echo "Instalando dependencias del proyecto..."
".venv/bin/python" -m pip install -r requirements.txt
echo "Dependencias instaladas correctamente."
