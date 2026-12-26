
$PY cooja/entrena.py correr --par ${2:-5} --modelos rf xgb_nodo
COOJA_AUSENTE=1 EXTREMO=.5 PARTE=.4 SOLO="rf_nodo xgb" $PY cooja/arboles_des.py --par ${2:-5}
