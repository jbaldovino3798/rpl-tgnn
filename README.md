# RPL attack detection in unseen networks: code

Code of the article "Detecting and Locating RPL Routing Attacks in Unseen Networks With a Temporal Graph Neural Network"
(J. M. Baldovino Díaz and D. Jabba Molinares, Universidad del Norte).

The code was written with Claude, a generative AI system by Anthropic, under the direction of the authors, as declared in the article.
Identifiers are in Spanish.

## Requirements

- Simulation (Ubuntu 22.04): `bash cooja/instalar.sh` downloads and builds the exact versions used of
  [uu-core/IoT-Attacks-IDS](https://github.com/uu-core/IoT-Attacks-IDS) (`8fa707f`), Contiki-NG (`27cbe8c`), and Cooja (`86aaa5e`). None of them is redistributed here.
- Training and evaluation: Python 3.11 and `requirements.txt`. The neural networks were trained on a GPU.

## Steps

| Step | Command |
|---|---|
| Simulate the 30 networks of the final test | `LOTE=lote3 DESDE=201 NUEVOS='--nuevos --tercera' bash cooja/lote.sh` |
| Check the traces, also against `tshark` | `python cooja/revisar.py trazas <plan.json> <traces>`, `python cooja/revisar.py tshark <raw folder> <simulations>` |
| Prepare the data | `bash cooja/confirma3.sh preparar` |
| Train the proposed model, its variants, and the T-GCNs | `bash cooja/confirma3.sh gpu` and `bash cooja/confirma3.sh paper` |
| Train the tree models | `bash cooja/confirma3.sh arboles` |
| Compute the tables | `bash cooja/confirma3.sh tablas` |
| Train the compressed versions with the development networks and choose one | `bash cooja/comprime.sh desarrollo`, then `python cooja/elige_compresion.py` |
| Train the chosen version (comprime.sh) and its twin for the final test | `bash cooja/comprime.sh final 32 2 67` |
| Table of the compressed model (after comprime.sh) | `ELEGIDO="c32_2_dest\|q4\|cuatro" GEMELO=c67_0_dest COMP=runs_comp/denso3 COOJA_DENSO=data/cooja/denso3 COOJA_CORRIDAS=runs_cooja3 COOJA_TABLA=results/_audit/cooja3_compresion.json python cooja/confirma_comp.py tercera` |
| C program of the compressed model: size and same scores (after comprime.sh) | `COOJA_DENSO=data/cooja/denso3 python cooja/mide_comp.py runs_comp/denso3 c32_2_dest c67_0_dest 4 <folder>` |

Set `PYTHON` and `GPU_PYTHON` to the interpreters to use. The first and second sets of networks use `lote.sh` with `DESDE=1`, and with
`LOTE=lote2 DESDE=101 NUEVOS=--nuevos`.

## Main files

| File | Content |
|---|---|
| `tgnn_ref.py` | Proposed model (`TGNNR`), T-GCN (`TGCN`), features, and tree models |
| `cooja/dos_vistas.py` | Fabricated attacks and the decision with and without messages |
| `cooja/gpu.py` | Training of many networks at once |
| `cooja/comprime.py` | Distillation and integer versions |
| `cooja/c/`, `cooja/a_c.py` | Compressed model in C, without dynamic memory (used after `comprime.py`) |
| `cooja/entrena.py`, `cooja/confirma3.py` | Metrics, comparison rules, and tables |
| `cooja/redes.py` | Networks, attacks, and normal changes |
| `resultados/` | Results reported in the article, for every network and attack |
