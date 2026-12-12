#!/usr/bin/env bash
# ==============================================================================
# Script de Automatización Completa: Swift-Qwen4-35B-A3B (GSQ-RCO IQ2_S)
# Optimizado para Arch Linux (Xeon E5-2650 v4 + RTX 1080 8GB VRAM + 32GB RAM)
# ==============================================================================

set -euo pipefail

# --- Configuración de Rutas y Entorno ---
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QWEN4_DIR="$ROOT_DIR/Qwen4"
DATOS_DIR="$QWEN4_DIR/datos"
MODELS_DIR="$DATOS_DIR/models/qwen4-35b-a3b-swift-iq2_s"
PACKS_DIR="$DATOS_DIR/packs/qwen4-35b-a3b-swift-iq2_s"
INSTALL_DIR="$DATOS_DIR/install"
LOGS_DIR="$DATOS_DIR/logs"
SPILL_DIR="$DATOS_DIR/conversation-spill"

TERMINAL_DIR="$HOME/.local/share/strata/terminal/0.1.78"
ENGINE_DIR="$HOME/.local/share/strata/components/shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda12"
PYTHON_BIN="$TERMINAL_DIR/python/bin/python3.12"

HF_BASE_URL="https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-GGUF/resolve/main"

export PYTHONUTF8=1

echo "======================================================================"
echo " Starting Strata Swift Qwen4-35B-A3B Setup"
echo " Target Arch: Linux x86_64 (Xeon + GTX 1080 8GB VRAM)"
echo " Workspace: $ROOT_DIR"
echo "======================================================================"

# --- Paso 1: Estructura de Directorios ---
echo -e "\n[Paso 1/5] Creando directorio de datos y subcarpetas..."
mkdir -p "$MODELS_DIR" "$PACKS_DIR" "$INSTALL_DIR" "$LOGS_DIR" "$SPILL_DIR"
echo "✓ Estructura de carpetas verificada."

# --- Paso 2: Descarga de Archivos de HuggingFace ---
echo -e "\n[Paso 2/5] Descargando componentes del modelo desde HuggingFace..."

FILES=(
    "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
    "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
    "mmproj-Qwen4-35B-A3B-BF16.gguf"
)

for file in "${FILES[@]}"; do
    target_path="$MODELS_DIR/$file"
    file_url="$HF_BASE_URL/$file"
    echo "--> Verificando $file..."
    curl --fail -L --retry 5 -C - -o "$target_path" "$file_url"
done
echo "✓ Descargas finalizadas y verificadas."

# --- Paso 3: Procesamiento de Herramientas del Modelo ---
echo -e "\n[Paso 3/5] Ejecutando herramientas de preparación de Strata..."

# 3.1 MTP Runtime
echo "--> [3.1] Generando runtime MTP (bloque 40)..."
"$PYTHON_BIN" "$TERMINAL_DIR/tools/qwen4_mtp_rt.py" \
    --out "$MODELS_DIR/mtp-rt-blk40" \
    --blk 40 \
    --force

# 3.2 Split GGUF
echo "--> [3.2] Extrayendo trunk de 40 capas desde los sharded GGUF..."
"$PYTHON_BIN" "$TERMINAL_DIR/tools/qwen4_split_gguf.py" \
    "$MODELS_DIR/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" \
    "$MODELS_DIR/trunk40-Swift-IQ2_S.gguf" \
    --last 40 \
    --force

# 3.3 IQ Pack
echo "--> [3.3] Generando IQ pack y paquete de tokenizador..."
"$PYTHON_BIN" "$TERMINAL_DIR/tools/iq_pack.py" \
    --in-dir "$MODELS_DIR" \
    --out-dir "$PACKS_DIR" \
    --force

# 3.4 Profile Generation
echo "--> [3.4] Generando perfil uniforme de expertos..."
"$PYTHON_BIN" -c "from strata_control.qwen4_family import write_uniform_profile; write_uniform_profile('$MODELS_DIR/expert-profile-40x256.bin')"

echo "✓ Herramientas procesadas con éxito."

# --- Paso 4: Generación de Configuración JSON ---
echo -e "\n[Paso 4/5] Generando archivo de configuración JSON..."
JSON_CONFIG="$INSTALL_DIR/strata-qwen4-35b-a3b-swift-gsq-rco-iq2_s.json"

cat <<EOF > "$JSON_CONFIG"
{
  "exe": "component:strata-q4-lite",
  "backend": "cuda",
  "arch": "qwen4exp_q4_lite",
  "model_name": "qwen4-35b-a3b-swift-gsq-rco-iq2_s",
  "cwd": "$TERMINAL_DIR",
  "args": [
    "--pack", "$PACKS_DIR",
    "--native", "$MODELS_DIR/trunk40-Swift-IQ2_S.gguf",
    "--native-dense-gguf", "$MODELS_DIR/trunk40-Swift-IQ2_S.gguf",
    "--ple-gguf", "$MODELS_DIR/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    "--expert-profile", "$MODELS_DIR/expert-profile-40x256.bin",
    "--expert-cache", "auto",
    "--prefill", "auto",
    "--vram-reserve-mib", "1024",
    "--kv", "int8",
    "--vision",
    "--spec", "2",
    "--max-context", "262144",
    "--kv-resident", "32768",
    "--ple-io", "mmap",
    "--lookup-max-t", "0",
    "--suffix-draft", "0"
  ],
  "lib_dirs": [
    "$ENGINE_DIR"
  ],
  "tokenizer": "$PACKS_DIR/tokenizer",
  "parallel": 1,
  "host": "0.0.0.0",
  "port": 8080,
  "api_key": "none",
  "open_browser": false,
  "log": "$LOGS_DIR/strata-qwen4-35b-a3b-swift-gsq-rco-iq2_s.log",
  "drafting": "off",
  "thinking": "on",
  "effort": "xhigh",
  "reasoning_effort": "xhigh",
  "qwen4_mtp": "$MODELS_DIR/mtp-rt-blk40",
  "qwen4_mtp_mode": "on",
  "qwen4_mtp_spec": 3,
  "vision": {
    "exe": "$ENGINE_DIR/strata-vision",
    "mmproj": "$MODELS_DIR/mmproj-Qwen4-35B-A3B-BF16.gguf",
    "model": "$MODELS_DIR/trunk40-Swift-IQ2_S.gguf",
    "gpu": false,
    "threads": 12,
    "max_tokens": 300
  },
  "env": {
    "STRATA_SPEC_COST": "1"
  }
}
EOF
echo "✓ Configuración escrita en: $JSON_CONFIG"

# --- Paso 5: Generación del Script Lanzador ---
echo -e "\n[Paso 5/5] Generando script lanzador 'iniciar-swift-iq2_s.sh'..."
LAUNCHER="$ROOT_DIR/iniciar-swift-iq2_s.sh"

cat <<EOF > "$LAUNCHER"
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
QWEN4_DIR="\$ROOT_DIR/Qwen4"
STRATA_DATA_DIR="\$QWEN4_DIR/datos"
STRATA_INSTALL_DIR="\$STRATA_DATA_DIR/install"
TERMINAL_DIR="\$HOME/.local/share/strata/terminal/0.1.78"
PYTHON_BIN="\$TERMINAL_DIR/python/bin/python3.12"

export PYTHONUTF8=1

if ss -tuln | grep -q ':8080 '; then
    echo "El puerto 8080 está ocupado. Libera el puerto antes de iniciar Swift." >&2
    exit 1
fi

echo "Iniciando servidor Strata con Swift-Qwen4-35B-A3B IQ2_S en http://localhost:8080..."
exec "\$PYTHON_BIN" -I -B -X utf8 "\$TERMINAL_DIR/serve/server.py" \\
    --engine strata \\
    --config "\$STRATA_INSTALL_DIR/strata-qwen4-35b-a3b-swift-gsq-rco-iq2_s.json" \\
    --port 8080 \\
    --no-api-key
EOF

chmod +x "$LAUNCHER"
chmod +x "$ROOT_DIR/setup-swift-iq2_s.sh"
echo "✓ Script lanzador creado en: $LAUNCHER"

echo -e "\n======================================================================"
echo " ¡Proceso de instalación y preparación completado con éxito!"
echo " Para iniciar el modelo en cualquier momento, ejecuta:"
echo "   ./iniciar-swift-iq2_s.sh"
echo "======================================================================"

