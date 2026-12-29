#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# © 2026 Miguel Elías Flores. Sólo Linux x86-64.
set -euo pipefail
umask 077
export LC_ALL=C
origen="$(cd "$(dirname "$0")" && pwd)"
modo="$1"
serie="$2"
case "$modo-$serie" in humo-1|humo-2|serie-1|serie-2|preparar-1|preparar-2) ;; *) exit 2;; esac
[[ "$(uname -m)" == x86_64 ]]
for herramienta in g++ curl sha256sum nproc tar timeout; do command -v "$herramienta" >/dev/null; done
# La carpeta se crea vacía en un entorno temporal. Se puede reutilizar para comprobar otra serie.
if [[ $# == 3 ]]; then sitio="$3"; else sitio="$(mktemp -d /tmp/vidaprefijo.XXXXXXXX)"; fi
[[ "$sitio" == /* && -d "$sitio" && ! -L "$sitio" ]]
cd "$sitio"
bin="$sitio/llama-b13802"
n="$(nproc)"
if (( n>3 )); then n=3; fi
export OPENBLAS_NUM_THREADS="$n"
export OMP_NUM_THREADS="$n"
export MKL_NUM_THREADS="$n"
export OMP_DYNAMIC=FALSE
function registrar_estado {
  printf '%s VIDA3 FUENTE %s\n' "$(date +%s%6N)" "$1"
}
fase=inicio
trap 'registrar_estado "FALLO_$fase"' ERR
function validar_archivo {
  printf '%s  %s\n' "$1" "$2" | sha256sum --quiet -c -
}
function descargar_archivo {
  local archivo="$1" hash="$2" url="$3" limite="$4" segundos="$5"
  fase="$archivo"
  if [[ ! -e "$archivo" ]]; then
    [[ ! -e "$archivo.part" ]]
    curl --silent --show-error --location --fail --proto '=https' --proto-redir '=https' \
      --connect-timeout 18 --max-time "$segundos" --max-filesize "$limite" --retry 1 --retry-delay 2 \
      --output "$archivo.part" "$url"
    validar_archivo "$hash" "$archivo.part"
    mv "$archivo.part" "$archivo"
  else
    [[ -f "$archivo" && ! -L "$archivo" ]]
    validar_archivo "$hash" "$archivo"
  fi
}
rev=cf8334daa97a30a5ec5bae9c16469afbf5999e58
cab="https://raw.githubusercontent.com/ggml-org/llama.cpp/$rev"
gg="$cab/ggml/include"
registrar_estado INICIO
descargar_archivo llama.h 5709e3079e193accfc386c84cd7b0955aab0aa24278c50ef276efc4c33172191 "$cab/include/llama.h" 300000 32
descargar_archivo ggml.h 08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159 "$gg/ggml.h" 300000 32
descargar_archivo ggml-alloc.h d759012aa9a7ec0bc9b23a690d17bb42d56d839b2131d7ac3e65d45f764eac84 "$gg/ggml-alloc.h" 300000 32
descargar_archivo ggml-backend.h 9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482 "$gg/ggml-backend.h" 300000 32
descargar_archivo ggml-cpu.h 316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e "$gg/ggml-cpu.h" 300000 32
descargar_archivo ggml-opt.h 3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2 "$gg/ggml-opt.h" 300000 32
descargar_archivo gguf.h 108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa "$gg/gguf.h" 300000 32
descargar_archivo motor.tar.gz 4582376e01b3f28c7c5e7dc17aea933d70bff955adeae9b5d7ebdacc1dcddb7e \
  https://github.com/ggml-org/llama.cpp/releases/download/b13802/llama-b13802-bin-ubuntu-x64.tar.gz 24875972 95
fase=compilar
if [[ ! -d "$bin" ]]; then tar xzf motor.tar.gz --no-same-owner; fi
[[ -d "$bin" && -f "$bin/libllama.so" ]]
g++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off -I"$sitio" "$origen/comun9.cpp" \
  -L"$bin" -Wl,-rpath,"$bin" -lllama -lggml -lggml-base -pthread -o "$sitio/comun9"
registrar_estado MOTOR_LISTO
if [[ "$modo" == preparar ]]; then exit 0; fi
descargar_archivo modelo.gguf 17670346b4260ddcb0173965145155885024f3c9a4a24389a3370751edbcde24 \
  https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_0.gguf 5379417312 415
fase=inferencia
[[ "$(stat -c %s modelo.gguf)" == 5379417312 ]]
registrar_estado PESOS_LISTOS
timeout 1150 "$sitio/comun9" "$modo" "$serie" "$sitio/modelo.gguf" "$bin" "$n" 1130
