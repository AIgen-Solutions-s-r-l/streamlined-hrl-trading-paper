# Risposta alla seconda revisione indipendente

26 dicembre 2026 · #95 · revisione nella pull request #124 (`docs/review/2026-12-26-hrl-v2-second/REVIEW-2.md`, versione esaminata `b1866e8`)

## Due errori dell'operatore

1. **Che cosa era stato addestrato prima del congelamento (N1).** Il protocollo dello studio di esecuzione, il paper e la pagina dei risultati dicevano che prima del congelamento gli agenti erano stati addestrati solo per due aggiornamenti. È falso. La prova tecnica E0 misurava anche la velocità, con quattro aggiornamenti consecutivi di 128 episodi per ciascuno di quattro agenti, in tutte e tre le sue esecuzioni. Gli esiti venivano scartati. I file conservano tempi, memoria, velocità e metadati.
2. **La prenotazione di E0.** Il protocollo attribuisce l'esecuzione riuscita a `c9f351cd`, che è la seconda, fallita. Quella riuscita è `b1164d38`. L'errore era già annotato dal 25 dicembre.

Il protocollo congelato non è stato modificato. Le rettifiche sono in `docs/exec-study-results.md`, sezione «Rectifications to the frozen protocol», e in `docs/decisions/XL.md`. Nessuna cambia una regola, un numero usato dallo studio o il verdetto.

## Rilievo per rilievo

I dieci rilievi sono stati controllati su file e codice, e sono tutti fondati. I numeri di riga senza file sono di `manuscript/paper.tex` in questa versione. Ogni correzione ha una riga in `docs/errata.md`.

| Rilievo | Verificato | Che cosa è cambiato e dove, o perché no |
|---|---|---|
| N1 | sì: `run_exec.py:1335–1377` ai tre commit, i tre `bench.json` della release (3 ripetizioni, 128 episodi, quattro agenti) | §13, riga 1909: prove di due aggiornamenti e misure di velocità di quattro, su flussi di prova, con esiti scartati; il consenso è un commento dell'operatore, non una revisione formale. Rettifica datata in `docs/exec-study-results.md:84` e in `docs/decisions/XL.md:2170`. Manuale corretto: `docs/exec-study-runbook.md:129`. `checks/exec_paper.py` confronta le tre esecuzioni con il registro e i quattro aggiornamenti con l'unico `bench.json` nel repository; gli altri due sono stati letti dalla release. |
| N2 | sì: `run_campaign.py:252–262, 289–318, 458–474` | §10.1, righe 1528 e 1538: test e intervalli descrivono le configurazioni selezionate e non ripetono la selezione; l'appaiamento usa la stessa chiave di inizializzazione, non pesi uguali. Anche `docs/m1-results.md:273`. I conteggi della revisione non sono riportati: sono una sua diagnostica successiva ai risultati. |
| N3 | sì: ricalcolato da `per_seed.json`, da −0,005531 a +0,000158 pp | H4 aggiunta alla riga 1652 e in `docs/m1-results.md:28`. Tabella 7, riga 1554: i due estremi superiori sono −0,0003, con una nota nella didascalia. |
| N4 | sì | §9.3, righe 1124–1136: i primi tre fattori sono la parte di mercato e portafoglio; un quarto contiene, per ciascun livello, mandato, scadenza e memoria contabile, comprese le ultime 168 perdite di M1, con l'esempio 100/125. Riga 1140: nel §9.3 limiti di rischio e scadenza sono fissati; in M1 la scadenza è scelta dall'agente strategico negli agenti a due livelli e da quello tattico in HRL3. |
| N5 | sì: rifatto il conto, nel base 737.273 aperture su 737.280 differiscono dalla chiusura corrente, 737.148 di oltre una parte per milione; zero negli altri quattro scenari | Tabella 6, riga 1521, e testo alla riga 1505: il prezzo di riferimento è la chiusura corrente, spread e impatto lo spostano contro chi esegue, la posizione è valorizzata alla chiusura successiva. `checks/m1_bars.py` riporta ora la quota oltre una parte per milione. **Il commento nel codice resta com'è**: l'albero `experiments/m1/` è ancora `8b2ef8a`, quello fissato da A9 e richiamato, tramite il commit, dai `config.json`; cambiarlo lo farebbe sembrare diverso da ciò che è stato eseguito. Spiegazione in `docs/m1-results.md:311`. |
| N6 | sì | Abstract (riga 39), §10 (righe 1646, 1648, 1678), §14 (righe 1956, 1967) e `docs/arxiv-submission.md`: ELTRA non ha previsto bene rendimento e volatilità, la diagnostica indica poco segnale nel regime, nessun limite per ogni previsore. Riga 764: «not measured» riguarda l'HMM e lo studio v1, distinto dal 44,3% di ELTRA. |
| N7 | sì | Riga 1670: il determinismo è riferito a buy-and-hold, `random` ha una chiave per seed. `docs/m1-results.md:24`: delle due ipotesi sostenute, la coppia quasi liquida è quella di H2. La frase simile in `docs/hrl-search.md:162` resta: è il testo del protocollo della ricerca. |
| N8 | sì: `docs/hrl-search.md` contiene A8 | §12, riga 1902: sette voci durante la ricerca, poi A8 che rettifica A4 e registra la chiusura; lo stop è attribuito ad A7 e la regola sull'orologio ad A6, per nome. Anche `docs/hrl-search-results.md` (riga 3 e tabella) e `docs/release-checklist.md`. |
| N9 | sì | §1, riga 69: rimando al cambio di decisione di H1 nel §10.5 e intervallo di H5 sui percorsi. §9.7, riga 1475: aggiunta la release delle repliche. |
| N10 | sì: `04f7a39` misura gli episodi 0–2047 e usa il 38%, `8943a28` gli episodi 256–2303; 1.792 in comune | Rettifica in `docs/exec-study-results.md:97`: gli episodi escludono la scansione iniziale ma hanno informato il progetto; 15,78 bp è un valore di progetto. Il §13 non cambia su questo punto, perché parla già di «design episodes». |
| Prenotazione di E0 nel §10 del protocollo | sì, nel registro | Già annotata il 25 dicembre, ora in `docs/exec-study-results.md:80`. |
| R2, residuo | sì | È N4. |
| R4, residuo | sì | È N6. |
| R7, residuo | sì | Sono N1, N8 e N9. |
| Abstract: +0,041 e +0,044 | sì | Fatto, nel paper e in `docs/arxiv-submission.md`. |
| +0,17 di H5 è relativo a una regola in perdita | sì | Detto nel §1, riga 69. Nell'abstract «loss-making buy-and-hold». |
| Il 2,41% è una media sui dati di sviluppo | sì | Nell'abstract «averaged» invece di «earned»; «development data, assumed costs» c'era già. |
| R7: la cancellazione senza lettura (A1 di M1) non è verificabile | sì | Aggiunto alla riga 1528. |
| R3: confronto con una regola passiva a esposizione fissata | sì, manca | Nessun cambiamento. La revisione stessa sconsiglia di aggiungerlo a posteriori. |
| Accesso ai materiali al rilascio | sì, il repository è privato | Nessun cambiamento: il §9.7 dice già che l'accesso è su richiesta fino al rilascio. Il passaggio a pubblico spetta all'autore, e così la licenza e la pubblicazione delle due release del 25 dicembre, ancora da decidere (`docs/release-checklist.md`, punto 8). |
| Ricostruzione della v1 e note di infrastruttura in appendice | è un suggerimento di struttura | Nessuna sezione spostata. **Aperto per l'autore.** Il §11 resta nel corpo per sua decisione del 26 dicembre 2026. |

## Che cosa non è cambiato

Nessun risultato, nessun file sotto `results/` o `experiments/`, nessuna riga del protocollo di esecuzione, di `docs/protocol-m1.md` o di `docs/hrl-search.md`. Non è stato addestrato nulla.
