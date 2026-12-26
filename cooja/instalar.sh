#!/bin/bash

set -e
AQUI=$(cd "$(dirname "$0")" && pwd); R=$HOME/redes; mkdir -p "$R"
sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q build-essential git python3 python3-numpy openjdk-11-jdk-headless tshark
export JAVA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")
trae() { [ -d "$R/$1/.git" ] || git clone -q --filter=blob:none "$2" "$R/$1"; git -C "$R/$1" checkout -q "$3"; git -C "$R/$1" log -1 --format="$1 %h %cd"; }
trae uu https://github.com/uu-core/IoT-Attacks-IDS.git 8fa707f
trae contiki-ng https://github.com/contiki-ng/contiki-ng.git 27cbe8c
trae cooja https://github.com/STACK-ITEA-Project/multi-trace-cooja.git 86aaa5e
(cd "$R/cooja" && ./gradlew --console=plain -q installDist)
ls "$R"/cooja/build/install/cooja/bin/cooja
rm -rf "$R/base"; mkdir -p "$R/base"; cp -r "$AQUI/app" "$R/base/app"; cp -r "$R/uu/services/network-attacks" "$R/base/network-attacks"

for p in udp-server udp-client; do
  (cd "$R/base/app" && env -i PATH="$PATH" LIBNAME='$(BUILD_DIR_BOARD)/mtype1.cooja' COOJA_VERSION=2022052601 CLASSNAME=Lib1 COOJA_SOURCEDIRS= COOJA_SOURCEFILES= CC=gcc EXTRA_CC_ARGS= make -j"$(nproc)" $p.cooja TARGET=cooja)
  ls -l "$R/base/app/build/cooja/mtype1.cooja"; rm -rf "$R/base/app/build"
done
echo "los programas de los nodos compilan"
"$JAVA_HOME/bin/java" -version 2>&1 | head -1; nproc; echo LISTO
