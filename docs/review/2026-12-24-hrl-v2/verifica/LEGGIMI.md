# Verifiche della review tecnica

Manoscritto di Alessio Rocchi, *Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading*, v2. La [copia analizzata](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/tree/cbda5814ad7afa311c9351762316e8c1e89669d8) ha come commit `cbda5814ad7afa311c9351762316e8c1e89669d8`. Gli script sono esterni al repository e si limitano a leggere i file, ricostruire serie sintetiche ed eseguire inferenza. Tutte le nuove diagnostiche della review sono esplorative. I risultati numerici sono inclusi nella cartella `risultati`.

## Esecuzione

Servono la copia indicata, l'ambiente di `experiments/m1` e, per i soli script che analizzano ELTRA, l'archivio primario della [release M1](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/releases/tag/m1-campaign-2026-12-18). L'accesso a GitHub può richiedere autorizzazione. I comandi seguenti partono dalla radice della copia indicata. Impostare `VER` sulla cartella che contiene questo documento e `DATI` sulla cartella con gli archivi.

```sh
VER="/percorso/assoluto/verifica"
DATI="/percorso/assoluto/dati"
M1="$DATI/m1-campaign-2026-12-18-raw.tar.gz"
python3 "$VER/serie.py" .
uv run --project experiments/m1 --frozen python "$VER/verifica_m1.py"
uv run --project experiments/m1 --frozen python "$VER/regimi.py"
uv run --project experiments/m1 --frozen python "$VER/diagnostica.py" "$M1" .
uv run --project experiments/m1 --frozen python "$VER/validazione.py" "$M1" .
uv run --project experiments/m1 --frozen python "$VER/validazione.py" "$M1" . --nuovo
```

Per ottenere gli archivi dalla radice del repository si può usare `gh release download m1-campaign-2026-12-18 -D "$DATI"`. Verificare i tre hash con `(cd "$DATI" && shasum -a 256 -c -) < results/m1/m1-campaign-raw-SHA256SUMS`. I due script che leggono file serializzati richiedono l'archivio primario con l'hash del commit esaminato. L'ambiente M1 usato nella review è Python 3.11.12, JAX 0.10.2, NumPy 2.4.6, SciPy 1.17.1, CPU Apple Silicon. Le ultime cifre e i conti vicino alla tolleranza possono cambiare su un altro sistema.

## Cosa calcola ogni script

- `verifica_m1.py` ricostruisce i cinque test appaiati, la procedura di Holm e le soglie di potenza, poi rigenera i 5.120 percorsi con le chiavi del test, 720 barre decisionali per episodio. I gruppi di esposizione e l'esclusione di un seed alla volta sono descrittivi. I costi e gli ordini non vengono ricalcolati. Risultati in `seed_barre.txt`.
- `diagnostica.py` legge le metriche già salvate dei 20 encoder. Confronta la media di ciascuna delle 12 metriche orarie aggregate per episodio presenti nei file di test con il riepilogo di ciascun metodo e seed. Ricostruisce il lordo contabile a parità di ordini. Risultati in `diagnostica.txt`.
- `validazione.py` ricalcola l'inferenza degli encoder originali, senza aggiornare parametri o normalizzatori. Il campione usa le chiavi delle righe 220-226 di `experiments/m1/run_campaign.py` e la funzione di campionamento di `m1/eltra.py`. Le 4.096 finestre sono comuni ai 20 modelli e possono sovrapporsi. L'R² è calcolato per modello come 1 meno il rapporto fra somma degli errori al quadrato e somma dei quadrati degli scarti dalla media osservata nel gruppo. Si riporta la media dei 20 R². La quota fra scenari è 1 meno il rapporto fra somma dei quadrati entro i gruppi e somma totale dei quadrati. Le medie di gruppo usano le etichette a posteriori e servono soltanto come diagnostica. Per lo stress su massimi e minimi si modificano le feature, anche nel periodo di preparazione, a parità di chiusure, finestre, target e pesi. Si tratta di una perturbazione fuori dalla distribuzione di addestramento. L'opzione `--nuovo` ripete l'analisi su una banca di 512 nuovi percorsi dalla stessa legge, con chiave JAX 20261224 scelta nella review. Risultati in `validazione.txt` e `campione_aggiuntivo.txt`.
- `regimi.py` riproduce i calcoli sulla matrice di transizione e i momenti condizionali nello scenario base. Non misura il valore di una strategia. Risultati in `regimi.txt`.
- `serie.py` ricostruisce statistiche e sensibilità dello Sharpe dai quattro registri E1, E4, E4 con prezzi sostitutivi ed E5. Si compongono separatamente i rendimenti di portafoglio e benchmark in ogni mese, poi si sottraggono. La quota dei costi alle otto frontiere interne deriva dalla differenza fra rendimenti lordi e netti registrati nei due giorni adiacenti a ciascuna. Risultati in `serie.txt`.

## Verifiche del repository

In una copia separata è stato eseguito `checks/run_all.sh` con Bash 5.3.20. I suoi 15 gruppi sono terminati, il confronto testuale ha segnalato differenze numeriche in quattro file. Si vedano `controlli.txt` e `differenze_controlli.diff`. Il comando rigenera file nella cartella checks.

Per la selezione delle configurazioni e le statistiche delle tre campagne ho seguito `checks/m1_results.py`, con i tre archivi e il file SHA256SUMS. Il resoconto è `ricostruzione_m1.txt`, con i percorsi locali abbreviati. Nelle tre campagne coincidono esattamente i file selection.json, per_seed.json e throughput.json. Gli scarti massimi assoluti di analysis.json sono 2,22 × 10^-16 nel primario, 1,67 × 10^-16 a metà costi e 4,16 × 10^-17 a costi doppi. Latenze GPU escluse come prescritto dallo script. Nessun nuovo addestramento, nessuna replica dei backtest dai file sorgente Binance, nessun accesso al campione futuro riservato.
