#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "=== Verificando dependencias del sistema ==="

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] No se encontró python3. Instálalo antes de continuar."
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[AVISO] No se encontró ffmpeg. Es necesario para masterizar a 48 kHz / 24-bit (-16 LUFS)."
  echo "        En Arch/Omarchy: sudo pacman -S ffmpeg"
  echo "        En Ubuntu/Debian: sudo apt install ffmpeg"
else
  echo "[OK] ffmpeg encontrado: $(ffmpeg -version | head -n 1)"
fi

echo ""
echo "=== Configurando entorno virtual (.venv) ==="

if command -v uv >/dev/null 2>&1; then
  echo "[OK] uv encontrado. Creando .venv e instalando numpy y scipy..."
  uv venv .venv --allow-existing
  uv pip install --python .venv/bin/python numpy scipy
else
  echo "[AVISO] uv no está instalado; usando python3 -m venv + pip."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install numpy scipy
fi

echo ""
echo "=== Listo ==="
echo "Python del proyecto: $ROOT_DIR/.venv/bin/python"
echo "Actualizar catálogo web: python3 update_catalog.py"
