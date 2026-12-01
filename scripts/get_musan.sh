#!/usr/bin/env bash
# Downloads MUSAN (openslr.org/17, about 11 GB) for the voice degradations. Skip it if the machine already has MUSAN.
# Usage: bash scripts/get_musan.sh DIR   -> DIR/musan/{noise,speech,music}
set -e
D="${1:?usage: bash scripts/get_musan.sh DIR}"; mkdir -p "$D"; cd "$D"
[ -f musan.tar.gz ] || wget -c https://www.openslr.org/resources/17/musan.tar.gz
tar xzf musan.tar.gz musan/noise musan/speech
echo "MUSAN ready: $D/musan"
