#!/bin/bash

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 COOJA_AUSENTE=1 PROB=0 GRAFO=.5 PARTE=.4 EXTREMO=.5; GPU="${GPU_PYTHON:-python} -W ignore -X utf8 cooja/comprime.py"
hecho() { [ "$(ls $COOJA_CORRIDAS/$1/s4*/w*.npz 2>/dev/null | wc -l)" = $2 ]; }
corre() { export COOJA_DENSO=data/cooja/$1 COOJA_CORRIDAS=runs_comp/$1; mkdir -p $COOJA_CORRIDAS; }
maestro() { hecho maestro${1:+_$1} 30 && echo "(ya) maestro $1" || COOJA_SEMILLAS="42 43 44" $GPU maestro $1; }
alumno() { hecho c$1_$2_dest $3 && echo "(ya) $1 $2" || $GPU alumno $1 $2 $4; }
case $1 in
  desarrollo) export COOJA_SEMILLAS=42; for q in denso2 denso; do corre $q; maestro; done; for q in denso2 denso; do corre $q; for m in "16 2" "8 1" "32 2" "16 1" "8 2"; do alumno $m 10; done; done;;
  final) corre denso3; export COOJA_SEMILLAS="42 43 44"; maestro; maestro tgcn; alumno $2 $3 30; alumno $4 0 30 tgcn;;
esac
