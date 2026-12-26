"""Verifica di ELTRA e dei risultati per episodio (campagna primaria M1).
Python 3.11+ con NumPy 2. Solo l'archivio della release con l'hash indicato.
Uso: python diagnostica.py /percorso/m1-campaign-2026-12-18-raw.tar.gz /percorso/del/repository
"""
from pathlib import Path
from collections import namedtuple
import hashlib, pickle, sys, tarfile, json
import numpy as np

EXPECTED = "dadce74d083f29757a9c6f0f8b85e9b5dc0b5894a42e1f381a4eca8695d207e4"
class Reader(pickle.Unpickler):
    # Legge soltanto gli array NumPy e due contenitori dati della release.
    classes = {
        ("m1.market","Normalizer"): namedtuple("Normalizer","mu sd"),
        ("m1.eltra","EltraState"): namedtuple("EltraState","params feat_mu feat_sd y_mu y_sd conf_sd"),
        ("numpy._core.multiarray","_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy","ndarray"): np.ndarray, ("numpy","dtype"): np.dtype}
    def find_class(self, module, name):
        return self.classes[module, name]

def main(path,root):
    with open(path,'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != EXPECTED:
            raise ValueError("L'archivio non coincide con quello della campagna primaria.")
    diag, data = {}, {}
    with tarfile.open(path,'r|gz') as f:
        for member in f:
            if not member.isfile() or not Path(member.name).name.startswith(('eltra_shard','test_shard')):
                continue
            obj = Reader(f.extractfile(member)).load()
            if "diag" in obj:
                diag.update(zip(obj['seeds'],obj['diag'],strict=True))
            else:
                for method,rows in obj['results'].items():
                    data.setdefault(method,{}).update(rows)
    assert sorted(diag)==list(range(20))
    print("ELTRA su 4.096 finestre di validazione comuni, 20 encoder")
    for k in sorted(diag[0]):
        x = np.array([v[k] for v in diag.values()],dtype=float)
        print(k, 'media, min, max, positivi:', x.mean(), x.min(), x.max(), (x>0).sum())
    rows = json.loads((root/'results/m1/m1-campaign-2026-12-18/per_seed.json').read_text())
    rows = [r for r in rows if r['scenario']=='all']
    assert len(rows)==12*20
    count=0
    for r in rows:
        rec=data[r['method']][r['seed']]
        assert len(rec['net_return'])==5120
        for k,v in rec.items():
            np.testing.assert_allclose(np.mean(v),r[k],rtol=0,atol=1e-12)
            count+=1
    print(count, 'medie per metodo e seed ricostruite dagli episodi e verificate.')
    print('Medie per metodo. Costi e rendimenti in punti base di capitale iniziale.')
    print('Lordo contabile = netto + spread + impatto + commissioni sui medesimi ordini.')
    for m in ['hrl2','flat','hrl3','hrl2_no_eltra','hrl2_no_skb','buy_and_hold','mean_reversion_z2']:
        net=np.array([v['net_return'] for v in data[m].values()])*1e4
        costs=np.array([sum(v[k] for k in ('spread_bps','impact_bps','fee_bps')) for v in data[m].values()])
        print(f'{m:20s} netto {net.mean():9.4f}   costi {costs.mean():9.4f}   lordo {(net+costs).mean():9.4f}')
if __name__=="__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
