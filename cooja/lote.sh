#!/bin/bash

set -e
C=$(cd "$(dirname "$0")" && pwd); H=$HOME/redes/${LOTE:-lote}; PAR=${1:-8}
revisa() { if ls "$H"/crudo/*.fallo.txt 2>/dev/null; then echo "HAY FALLOS"; exit 1; fi; }
[ -f "$H/crudo/plan.json" ] || python3 "$C/redes.py" limpias "$H/crudo" --redes 40 --desde "${DESDE:-1}"
if [ "$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['sims']))" "$H/crudo/plan.json")" = 40 ]; then
  python3 "$C/correr.py" "$H/crudo" --par "$PAR"; revisa
  python3 "$C/traza.py" convertir "$H/crudo" "$H/trazas"
  python3 "$C/redes.py" resto "$H/crudo" "$H/trazas" --redes 30 $NUEVOS
fi
python3 "$C/correr.py" "$H/crudo" --par "$PAR"; revisa; echo SIMULADO
python3 "$C/traza.py" convertir "$H/crudo" "$H/trazas"; echo CONVERTIDO
