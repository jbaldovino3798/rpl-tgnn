#!/bin/bash

set -e
PY="${PYTHON:-python} -W ignore -X utf8"; GPU="${GPU_PYTHON:-python} -W ignore -X utf8"; D=data/cooja/lote3; export COOJA_DENSO=data/cooja/denso3 COOJA_CORRIDAS=runs_cooja3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
M=$(pwd -W | sed 's|^\(.\):|/mnt/\L\1|'); wsl_() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -e bash -c "$1"; }; F=_fabricados
elegido() { W=g50_40x; P=0; }
red() { [ "$(ls $COOJA_CORRIDAS/$6/s4*/p*.npz 2>/dev/null | grep -vc tmp)" = 30 ] && echo "(ya) $6" || PROB=$1 GRAFO=$2 PARTE=$3 EXTREMO=$4 COOJA_AUSENTE=${5#0} $GPU cooja/dos_vistas.py $6 $7; } 
case $1 in
  revisar)
    wsl_ "cd '$M' && python3 cooja/revisar.py trazas ~/redes/lote3/crudo/plan.json ~/redes/lote3/trazas" > $D.revision.txt || true; tail -n 1 $D.revision.txt; grep REVISAR $D.revision.txt || true
    wsl_ "cd '$M' && python3 -c 'import json,os; print(*json.load(open(os.path.expanduser(\"~/redes/lote3/crudo/plan.json\")))[\"sims\"], sep=chr(10))' | xargs -P 8 -n 5 python3 cooja/revisar.py tshark ~/redes/lote3/crudo" > $D.tshark.txt; echo "tshark: $(grep -c IGUAL $D.tshark.txt) iguales, $(grep -c DISTINTO $D.tshark.txt || true) distintas";;
  preparar)
    elegido; mkdir -p $D; wsl_ "cp -r ~/redes/lote3/trazas ~/redes/lote3/crudo/plan.json '$M/$D/'"
    $PY cooja/datos.py $D/plan.json $D/trazas $COOJA_DENSO 8; $PY cooja/tgcn_paper.py datos $D/trazas 8;;
  gpu)
    elegido; red $P .5 .4 .5 1 $W$F sin_orden; red $P .5 .4 .5 1 ${W}_tgcn_nodo$F tgcn_nodo; red 0 .5 .4 0 0 g50_40$F sin_orden
    red $P 0 .4 .5 1 ${W}_sin_mensajes$F sin_orden_sin_mensajes; red 1 .5 .4 .5 1 ${W}_sin_memoria$F sin_orden; red $P .5 0 0 1 ${W}_reales sin_orden; red $P .5 .4 0 1 ${W}_sin_extremos$F sin_orden; red $P .5 .4 .5 0 ${W}_sin_arreglo$F sin_orden
    [ $W = g50_40x ] && red .5 .5 .4 .5 1 gm50_40x$F sin_orden || red 0 .5 .4 .5 1 g50_40x$F sin_orden
    $GPU cooja/gpu.py correr --modelos tgcn_sin_memoria;;
  arboles) 
    elegido; $PY cooja/entrena.py correr --par ${2:-5} --modelos rf_sin_memoria rf_nodo_sin_memoria xgb_sin_memoria; . cooja/mejores3.sh;;
  paper) $PY cooja/tgcn_paper.py correr ${2:-5};;
  tablas) elegido; export MODELO3=$W; for x in tercera anteriores; do COOJA_TABLA=results/_audit/cooja3_$x.json $PY cooja/confirma3.py $x > logs/cooja3_$x.log 2>&1 & done; wait;;
esac
