**MINOR REVISION** per SSRN e arXiv come working paper, prima della diffusione pubblica.

# Seconda revisione indipendente di *Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading*

26 dicembre 2026 · v2 `b1866e8` · #95

Il risultato che pubblicherei è circoscritto. Nella campagna primaria ognuna delle cinque politiche apprese perde contro la liquidità sulla media degli episodi, per tutti e 20 i semi di addestramento. Con le barre corrette cambia una decisione statistica importante per il confronto fra sistemi. La stima cambia di 0,0027 punti percentuali in 30 giorni. Nello studio di esecuzione nessuno dei 36 addestramenti supera la regola passiva in validazione. Non c'è una stima del vantaggio della gerarchia in quello studio.

**È stato rispettato l'impegno dell'autore?** Solo in parte, considerando l'intera storia. Il §12 cercava espressamente condizioni favorevoli alla gerarchia. A5 fu proposto dopo i risultati e fallì il controllo previsto, A6 modificò le regole conoscendo gli esiti e A7 cambiò la chiusura. La ricerca si fermò senza candidato e il testo lo dichiara. Non la conterei fra gli esperimenti condotti a regole fisse. I due nuovi interventi reggono meglio alla verifica. A9 precede le repliche, benché segua i risultati originali. Il protocollo di esecuzione precede il primo addestramento documentato della griglia di selezione, con una rettifica necessaria su cosa era già stato addestrato. Non trovo selezione di tentativi favorevoli. Gli esiti negativi sono nel testo e negli archivi del progetto. Al controllo il repository era ancora privato.

Per un working paper bastano rettifiche locali e l'accesso ai materiali al rilascio. Nessuna richiede un altro addestramento. Non considererei questa evidenza sufficiente per raccomandare l'architettura o concludere che due architetture si equivalgano.

## Esito dei sette rilievi del 24 dicembre

Ho letto prima il PDF e gli script della PR #93 (`2f47fb5`, versione esaminata `cbda581`), poi `docs/review/2026-12-24-hrl-v2-oracle/CONTRO-REVIEW.md` e la revisione. I riferimenti a righe del paper sono a `manuscript/paper.tex` di `b1866e8`. Uso pp per punti percentuali, bp per punti base (100 bp = 1 pp) e *seed* per il seme che identifica una ripetizione. HRL2 e HRL3 sono gli agenti a due e tre livelli, flat quello a livello unico. ELTRA è la rete di previsione e SKB l'archivio condiviso tra gli agenti.

| Rilievo | Stato | Prova e limite della frase attuale |
|---|---|---|
| R1 · Barre dei prezzi | Risolto | §§10.4–10.5, righe 1674–1736. Confermo 2.949.012 aperture fuori dall'intervallo su 2.949.120 barre trasformate originali, zero con A9. Chiusure e volumi invariati. La versione difettosa resta identificabile e le tre repliche sono affiancate agli originali. È corretta la riserva sul nuovo addestramento. N5 riguarda il prezzo di esecuzione nello scenario base. |
| R2 · Equazioni e implementazione | Parzialmente risolto | Righe 391–395, 412–439, 1142–1150. Ora la (12) e la (44) contano D premi, da 0 a D−1, con durata minima uno e scadenza inclusa. Per D=1 entra solo il primo premio. Il valore successivo ha fattore γᴰ. Il regime latente è separato dalla storia osservabile. La tabella 6 rende esplicite cadenze 24/4/1 ore, premi, rischio sulle ultime 168 perdite con zeri iniziali, costi e cassa negativa senza interessi. Sommare senza sconto nel giorno dà peso 1 all'ultimo premio invece di 0,98856. Resta incompleta la definizione dello stato in §9.3 (N4). |
| R3 · H1, H2, H5 | Risolto | Righe 1525, 1555–58, 1587–91, 1656–63 e §14. H1 confronta sistemi completi con ingressi e orologi diversi, 140.880 contro 32.899 parametri, 4,198 contro 0,842 milioni di operazioni per passo, rapporto dei tempi 1,14. La media di esposizione di flat nasconde 13 seed quasi liquidi e 7 quasi investiti. H2 riguarda la non inferiorità sul rendimento entro 0,25 pp per due politiche con esposizioni medie del 6,5% e 14,0%. H5 dipende dai percorsi fissati. Abstract e conclusione segnalano che l'intervallo che ricampiona anche i percorsi comprende zero. |
| R4 · Previsioni di ELTRA | Parzialmente risolto | Righe 488, 1611–41. Il regime classificato è quello corrente. La tabella per scenario documenta il fallimento delle previsioni all'interno dei gruppi. Le due rimozioni di componenti H3 e H4 cambiano anche gli ingressi. Rimane troppo generale il passaggio dal segnale debole misurato a ciò che sarebbe prevedibile in assoluto (N6). |
| R5 · Scala temporale della stima del vantaggio (GAE) | Risolto | Riga 1673 e §12, 1886–91. Senza terminazione, a 24 ore i pesi di un errore futuro sono 0,2885, 0,7263 e 0,9387 per decisioni ogni 1, 4 e 24 ore. In M1 l'effetto non è misurato. Nel §12 la sensibilità è documentata, la causalità resta aperta. |
| R6 · Dati reali | Risolto | §11, righe 1745, 1795–1818, tabella 13, §14. Il rendimento aritmetico della strategia di incasso dei differenziali con copertura (carry) è inferiore a quello dei titoli di Stato americani a breve termine. Ora si distinguono frequenza, riferimento, riavvii, ricalcolo successivo e riuso dei dati di sviluppo. Nessun test storico della gerarchia si può dedurre da queste regole. |
| R7 · Trasparenza e struttura | Parzialmente risolto | Riga 1521. Accanto a “evaluated once” figurano l'accesso accidentale A1, i sette lavori di test ripetuti e la replica. La cancellazione senza lettura è dichiarata, non verificabile. Il §10.4 conserva anche il caso con encoder già prodotti (A6–A8). I controlli ora tollerano i residui numerici. Abstract ridotto da circa 524 a 255 parole separate da spazi, guida alla lettura alle righe 67–76. Restano imprecisioni nel resoconto e nel rimando agli archivi (N1, N8, N9). |

R3 è risolto sul piano dell'interpretazione. Manca il confronto suggerito nella prima revisione con una regola passiva a esposizione fissata sulla validazione. Non lo aggiungerei a posteriori alla famiglia dei test. Il §13 impone gli stessi ordini ai due agenti, ma si ferma prima del confronto.

## Nuovi rilievi per gravità

Nessun rilievo bloccante o maggiore per la pubblicazione con le conclusioni ristrette del §14. Tutti i rilievi sotto sono minori. N1 è il primo da correggere per chi valuta la preregistrazione.

### N1 · Minore — Prima del congelamento ci furono anche sequenze di quattro aggiornamenti

“until then the agents had been trained only in smoke runs of two updates” (riga 1902) ripete `docs/exec-study-protocol.md:3–4,558,572–573` e `docs/exec-study-results.md:25`. Il breve test funzionale usa due aggiornamenti di quattro episodi (`experiments/xl/run_exec.py:112–115`). La misura di velocità è distinta. In `experiments/xl/run_exec.py:1335–1377,1403` il ciclo fa `bench_reps + 1` aggiornamenti, conservando parametri e stato dell'ottimizzatore. Solo il primo tempo è scartato. Nei **tre** `bench.json` di E0 leggo 3 ripetizioni, 128 episodi per aggiornamento e quattro agenti. Il codice dei tre commit coincide su questo punto (`storia.txt:152–154`, `esecuzione.txt:11–20`). Ogni agente fa quindi quattro aggiornamenti consecutivi per prova. Il codice valuta anche due volte l'ultimo blocco e scarta gli esiti. Resta traccia dei tempi. Non emerge una selezione sulle prestazioni.

**Correzione minima.** Distinguere le prove di due aggiornamenti dalle misure di quattro su flussi di prova, con esiti scartati. Registrare una rettifica datata fuori dal protocollo congelato, come per l'identificativo E0. Precisare anche che il consenso fu riportato in un commento dell'operatore, mentre il manuale prevedeva un'approvazione formale (cronologia sotto).

### N2 · Minore — Quanto varia la scelta del tasso di apprendimento

Righe 1521–31, 1556, 1662, `docs/protocol-m1.md:105–116`, `experiments/m1/run_campaign.py:252–262,289–318,458–474`. I percorsi di test sono separati. I 20 seed su cui si sceglie un tasso comune per agente sono però quelli dei modelli poi valutati. Il test t e il ricampionamento tengono fissa la scelta. Non misurano la variabilità di ripetere anche la selezione. Per HRL3 nella replica i due migliori rendimenti di validazione sono +0,000344 e +0,000494 pp.

Ho rimosso a turno un seed dalla sola validazione. Per HRL3 cambia il vincitore in 5 casi su 20 nell'originale e 8 nella replica. Ricampionando 20 seed con reinserimento, cambia in 4.488 e 4.857 casi su 10.000 (`repliche.txt:1–23`). È una diagnostica successiva. Non è un nuovo valore p e non dimostra che H2 cambi esito.

**Correzione minima.** Esplicitare che gli intervalli descrivono le configurazioni selezionate, senza ripetere la selezione, e che l'appaiamento usa la stessa chiave di inizializzazione. Reti di forme diverse non partono da pesi identici.

### N3 · Minore — Anche H4 cambia segno a metà costo

`docs/protocol-m1.md:166–173` richiede di indicare i cambi di segno. La riga 1645 cita H1, H3 e H5. Nell'originale H4 passa da −0,005531 a **+0,000158 pp** (p grezzo 0,9303). Lo confermano `repliche.txt` e `docs/m1-results.md:203–208`, mentre la sintesi a riga 28 lo omette. La replica a metà costo dà −0,000612. Questo non incide sul criterio (b) di A9, ristretto a H2 e H5.

**Correzione minima.** Aggiungere H4 con la dimensione trascurabile nel testo e nella sintesi. In tabella 7 (riga 1547) usare quattro decimali come in tabella 11 per i due estremi superiori di H4, entrambi −0,0003 invece di −0,000.

### N4 · Minore — Lo stato del §9.3 non contiene le variabili che la teoria usa

Le righe 1122–34 elencano osservazioni di mercato, pesi correnti e regime. La riga 1182 dice che lo stato include obiettivo e tempo residuo. La penalità di rotazione alla riga 1196 usa anche i pesi precedenti. Per la perdita dal massimo del §4.2 (riga 344), due conti con identici pesi e patrimonio 100 ma massimi 100 e 125 hanno perdite dello 0% e 20% (`numeri.txt`). L'ipotesi che la rete ricorrente riassuma la storia non completa la definizione del processo sottostante. Anche l'azione strategica alla riga 1133 omette l'urgenza e i limiti della formulazione del §4.

**Correzione minima.** Dichiarare lo stato elencato come sua parte di mercato e portafoglio. Aggiungere per ciascun livello mandato, scadenza e memoria contabile richiesta dal premio, comprese le perdite recenti se si descrive M1. Precisare quali componenti dell'azione sono fissate.

### N5 · Minore — Il prezzo di riferimento non coincide sempre con l'apertura successiva

`experiments/m1/m1/execution.py:3–11` dice “the simulator has no gaps”. In `simulator.py:88–97,112–136` solo i quattro scenari trasformati impongono l'uguaglianza. Nel base, su 737.280 passaggi, 737.273 aperture successive differiscono dalla chiusura corrente, 737.148 di oltre una parte per milione (`barre.txt`). Il codice prende la decisione sui dati correnti, applica spread e impatto alla chiusura corrente usando il volume successivo per l'impatto, poi valorizza alla chiusura successiva (`market.py:96–115`, `arms.py:212,264`, `execution.py:72–90`). È coerente con `docs/protocol-m1.md:49–54`. Non vedo il volume futuro nell'informazione usata per decidere.

**Correzione minima.** Correggere il commento e riportare in tabella 6 la convenzione di esecuzione alla chiusura più costi. La validità interna di una barra e la continuità fra barre sono due vincoli distinti.

### N6 · Minore — L'abstract estende troppo la conclusione sulla prevedibilità

“Within a scenario the simulator leaves almost nothing to predict 24 hours ahead” (riga 39, anche `docs/arxiv-submission.md:51`, §§10 e 14 alle righe 1639–41, 1671, 1949, 1960). Il §10 stesso identifica due variabili sufficienti nel modello, regime e distanza del log prezzo dal riferimento prima della trasformazione. La quota dell'1,0–3,2% della varianza della volatilità è quella spiegata dal **solo regime**. Il conto sul rendimento al prezzo di riferimento e la perturbazione del 10% non coprono l'intera distribuzione congiunta. Un cattivo risultato della rete e uno scarso segnale del regime non fissano il massimo raggiungibile da ogni previsore. Il §10.4 esclude già correttamente un limite ai profitti.

**Correzione minima.** Scrivere che ELTRA non ha previsto bene rendimento e volatilità a 24 ore entro scenario e che la diagnostica indica poco segnale nel regime per questi obiettivi. Qualificare anche “Regime Classification Accuracy: not measured” (riga 764) con il modello o lo studio a cui si riferisce, per distinguerlo dal 44,3% di ELTRA alla riga 1615.

### N7 · Minore — L'eccezione casuale e il confronto con buy-and-hold

“The rules are deterministic given the test episodes” (riga 1663) include per errore `random`. La regola estrae ordini con una chiave per seed (`docs/protocol-m1.md:115–116`, `experiments/m1/run_campaign.py:364`). Deviazione standard fra seed nel primario pari a 0,012115 pp per `random` e zero per `buy_and_hold` (`numeri.txt`). In `docs/m1-results.md:24–26` “Both supported hypotheses compare near-cash policies” contraddice la frase successiva. In H5 l'esposizione del secondo termine è 1,004.

**Correzione minima.** Riferire il determinismo a buy-and-hold e la coppia di politiche quasi liquide a H2. La riserva sull'intervallo di H5 resta valida.

### N8 · Minore — Il §12 conta sette emendamenti, l'archivio ne conta otto

Riga 1895, “seven dated amendments”, e `docs/hrl-search-results.md:3`. `docs/hrl-search.md:1418–1433` contiene anche A8, richiamato da `docs/exec-study-protocol.md:11`. A8 rettifica A4 sulle prove con dati reali e registra la chiusura. Fu A7 a cambiare la regola di arresto.

**Correzione minima.** Distinguere le sette voci fino ad A7 dalla successiva rettifica A8, chiamando per nome A7 quando si parla dello stop.

### N9 · Minore — Il lettore che si ferma al §1 perde la replica e il §9.7 non ne indica l'archivio

Alla riga 69 la sintesi del solo primario è letteralmente corretta. Letta isolatamente, nasconde il cambio di decisione di H1 e la dipendenza di H5 dai percorsi. A riga 1468 tutti gli episodi M1 sono rinviati a `m1-campaign-2026-12-18`. Quella release precede le repliche di una settimana (`download.txt`, `github.txt`).

**Correzione minima.** Nel primo punto del §1 aggiungere un rimando alla sensibilità di H1 nel §10.5 e l'incertezza di H5 sui percorsi. Nel §9.7 aggiungere `m1-replica-a9-2026-12-25`, già indicata nel README.

### N10 · Minore — Il campione di progetto ha già contribuito a giustificare la soglia del 50%

`docs/exec-study-protocol.md:68–70` descrive 2.048 episodi di `design_b` “that served no choice”. Il commit `04f7a39` usa gli indici 0–2047 e motiva il 50% anche con il 38% ottenuto dalla migliore regola senza memoria (6,05/15,75). In `8943a28` gli indici diventano 256–2303, così da escludere quelli della ricerca su rumore e sovrapprezzo. Restano **1.792 episodi comuni**. La motivazione in `docs/decisions/XL.md:1826` cita ora il 37% (5,82/15,78). Si vedano `storia.txt`, voci “Scelte sul campione di progetto”, e §13 del protocollo, decisione 2. La cronologia mostra l'uso nel ragionamento, senza stabilire quale numero abbia determinato la scelta. La soglia del 25% per proseguire era già nella prima bozza. I dati E1a sono distinti.

**Correzione minima.** Nella rettifica al protocollo precisare che questi episodi escludono la scansione iniziale e hanno informato il progetto. Presentare i 15,78 bp come valore di progetto, come già fa il paper, senza suggerire una verifica indipendente della soglia.

## Verifiche sulle repliche M1

### Data della regola e tentativi scartati

Ho confrontato la storia da `cbda581` fino alla PR #123, il contenuto di A9 al merge e oggi, `results/m1/replica-a9-launch-logs/`, i tre `config.json` e gli archivi delle release. Orari UTC, 24–25 dicembre (`storia.txt`).

| Evento | Riscontro |
|---|---|
| 24, 22:54:52 | `49dc92734c7d67ced2e1498c95d931338bb277cd`, albero `experiments/m1` pari a `8b2ef8ae0654638ac9bf2fd0b89489a1d4c55ec0`. È quello prescritto. |
| 22:55:54 e 23:00:43 | A9 in `aabc5c9` e merge #96 `5ea9da0`. Stessi criteri di oggi. Il codice precede l'emendamento. |
| Circa 23:01 | Primo lancio interrotto. L'operatore annota un limite errato di dieci minuti, arresto dopo circa tre minuti e nessuna lettura. Trovo 15 log, tre con avvio della macchina registrato. È un evento separato dai 28. |
| 23:05:45–00:58:27, poi fino alle 02:26:51 e alle 04:14:31 | Primaria, costi dimezzati e doppi in sequenza. Controllo delle regole prima di ciascuna aggregazione. |
| 25, 04:16:34 e 04:39:11 | Risultati `1304ea1` e A10 `6b30cdc`. A10 è un resoconto successivo. Non riscrive A9. |

**Giudizio sulla data.** Sì, secondo le tracce conservate. Lo script di lancio passa il commit prescritto e le configurazioni prodotte all'aggregazione lo registrano. Non c'è certificazione separata del codice di ogni macchina. La selezione locale e il controllo delle regole su CPU non riportano il commit locale. Entrambi sono ricostruibili dagli archivi e danno l'esito dichiarato. Il controllo aggiunto del dispositivo si ferma prima della campagna se manca la GPU.

**Indipendenza dagli esiti.** Su 120 combinazioni campagna × fase × seed, 93 riescono al primo tentativo, 26 al secondo e una al terzo. Nei 28 insuccessi trovo 14 conflitti Git prima della creazione della macchina, una connessione SSH assente dopo 600 secondi, 7 arresti al controllo CUDA e 6 scadenze con codice 124 prima della stampa del dispositivo. Il comando decide sulla presenza del risultato. Nessun successo è seguito da una ripetizione. Non trovo punteggi usati per rilanciare. La spiegazione tecnica è credibile. I sei log troncati e il lancio annullato non provano che nulla fosse mai stato prodotto o letto. Non è dimostrabile l'indipendenza statistica fra guasti e prestazioni ipotetiche dei tentativi persi.

### Ricalcolo indipendente di H1–H5

`verifica/repliche.py` legge i sei archivi, senza importare l'analisi di M1 né `checks/m1_replica_a9*.py`. Ho rifatto la scelta fra tre tassi dalla media di validazione sui 20 seed. Nel primario originale e nella replica vincono 0,001 per HRL2, HRL3 e senza SKB, 0,0001 per flat e 0,0003 senza ELTRA. Per campagna coincidono 2.880 medie con `per_seed.json`. Per ogni coppia originale–replica coincidono elemento per elemento i 1.680 vettori delle sette regole, su 20 seed e 12 misure. Nessuna imputazione per rendimento, esposizione o rotazione.

Per ogni seed ho mediato le differenze su 5.120 episodi. Il test t è bilaterale contro zero, salvo H2 unilaterale contro −0,25 pp. Holm corregge i cinque p per i confronti multipli. I due intervalli di confidenza (IC) al 95% sono individuali. Il primo riflette la variabilità fra seed, il secondo ricampiona anche 1.024 percorsi per scenario, mantenendo gli abbinamenti fra agenti, 2.000 volte.

| Replica primaria, HRL2 meno | Media pp | IC t 95% | IC ricampionato 95% | p grezzo | p Holm originale → replica |
|---|---:|---|---|---:|---:|
| H1 flat | +0,043624 | [0,01658, 0,07066] | [−0,03063, 0,13161] | 0,003166 | 0,052788 → 0,009498 |
| H2 HRL3 | +0,040083 | [0,01440, 0,06576] | [0,00937, 0,07891] | 7,45×10⁻¹⁶ | 1,17×10⁻¹³ → 3,72×10⁻¹⁵ |
| H3 senza ELTRA | +0,007370 | [−0,01610, 0,03084] | [−0,02019, 0,03385] | 0,518884 | 0,565221 → 0,870894 |
| H4 senza accesso a SKB | −0,002467 | [−0,00895, 0,00401] | [−0,01219, 0,00345] | 0,435447 | 0,081054 → 0,870894 |
| H5 buy-and-hold | +0,174649 | [0,15957, 0,18973] | [−0,08030, 0,40998] | 9,43×10⁻¹⁶ | 5,04×10⁻¹⁴ → 3,77×10⁻¹⁵ |

**Lettura di A9, punto 5** (`docs/protocol-m1.md:556–581`, righe 1724–36 del paper).

- **(a) Sì.** A 0,05 la replica respinge l'ipotesi di differenza nulla per H1 sui seed a percorsi fissi. Le altre quattro decisioni restano identiche.
- **(b) No.** H2 e H5 restano positive. Prima valevano +0,037013 e +0,172463 pp.
- **(c) No.** Le cinque medie delle politiche apprese sono negative, da −0,07456 a −0,02847 pp.
- **(d) No.** I cinque intervalli t appaiati al 90% della variazione di rendimento sono strettamente dentro ±0,25 pp. Il più largo, HRL3, è [−0,009865, +0,008097]. Il margine supera tutte le perdite medie del primario.
- A costi dimezzati nessun criterio scatta. A costi doppi scatta solo (a) per H4, p corretto da 0,0429 a 0,1426. La variazione di flat è −0,0274 pp [−0,0746, +0,0198]. Queste famiglie sono descrittive.

**“Materially different” per (a) soltanto è una lettura leale.** Se la replica fosse stata la campagna principale la decisione formale su H1 sarebbe opposta. È importante dirlo, come fa il §10.5. La deviazione standard delle differenze appaiate scende da 0,07037 a 0,05777 pp mentre la media passa da +0,04091 a +0,04362. La variazione di H1 è +0,002716 pp, intervallo t appaiato al 95% [−0,00585, +0,01128] sui seed, controllo aggiuntivo successivo ai risultati. Superare una soglia in una sola campagna non dimostra che le due stime differiscano. Restano gli stessi percorsi, entrambi gli intervalli incrociati comprendono zero, le stime sono inferiori a un decimo della soglia pratica di 0,5 pp e il nuovo addestramento impedisce di isolare la correzione delle barre. Né sostituirei il primario né descriverei H1 come stabile rispetto alla decisione.

## Studio di esecuzione

### Che cosa era noto, e quando

H indica l'agente gerarchico e F quello a livello unico. E0 è la prova tecnica, E1a la selezione dei parametri nel mercato con un segnale utile (controllo positivo). Ho confrontato protocollo, piano, manuale operativo, `docs/decisions/XL.md`, registro `results/exec-study/ledger.jsonl`, PR #119 e i due archivi di `exec-study-2026-12-25`. Orari UTC del 25 dicembre. Per ricostruire le decisioni contano tre tipi di informazioni.

1. **Risultati delle regole fisse già visibili.** Il ciclo dei costi di 16 ore, il rumore di deviazione standard 2 fra 1,5, 2 e 2,5, il sovrapprezzo di 80 bp e la condizione per attendere derivano da prove preliminari (`docs/decisions/XL.md:1816–1834`). La regola manuale è scelta fra 54 varianti su 256 episodi di `design_a`. Il compito è stato costruito per rendere conveniente usare il segnale. La scelta è legittima come progettazione. Il campione di N10 non è una dimostrazione indipendente di generalità.
2. **Velocità iniziale di agenti non addestrati.** La preferenza per una partenza comune è in `9d85296`. Definizione e procedura sono in `1d8bf12` alle 02:01:13, codice e risultati in `9041043` alle 02:11:10. L'ordine dei commit è coerente con la dichiarazione. Non data la prima esecuzione locale. Su `pace_calib` la quantità eseguita nella prima ora è fissata a metà fra esecuzione uniforme e regola passiva, separatamente per le due modalità. L'obiettivo è 9,445% a mercato e 8,810% passivo. Il totale 18,255% è vicino al 18,403% della passiva, ma questa esegue a mercato solo lo 0,783%. Sulla verifica separata `pace_check` il divario H meno F nel controllo positivo è −0,018 e +0,032 pp, massimo per cella 0,534 contro limiti 0,25 aggregato e 1 per cella. Passa in tutti e tre gli ambienti. La vecchia alternativa fallisce, come l'aggiustamento specifico di H-fixed (1,149), per cui è previsto partire senza correzione (`checks/exec_pace_calibration.out:8–28,54,66–69`). Questo allinea le quantità iniziali, senza garantire uguale esplorazione o attesa.
3. **Prove E0, tempi e risposte dell'autore.** E0 precede la firma. I numeri di velocità erano visibili. I valori economici di agenti addestrati non compaiono fra le motivazioni. Alle prove funzionali è stata affiancata la misura descritta in N1. La selezione fittizia di `experiments/xl/tools/exec_e0.py:69–84` serve a provare il percorso di conferma. Non è un'esecuzione di conferma dello studio.

| Prenotazione e ora | Cosa risulta dai file grezzi e dalla storia |
|---|---|
| `9d76bd13`, 06:02–06:19 | Errore di compilazione “Only one tiled scan per fusion is currently supported”. Alle 06:29:55 `4ec1b36` sostituisce la somma cumulativa con un prodotto per matrice triangolare. Stessa somma algebrica, possibile arrotondamento diverso. |
| `c9f351cd`, 06:35–06:47 | Il controllo del registro rifiuta il percorso della prova. Alle 06:52:05 `711cee4` lo sposta in una cartella temporanea senza disattivare il controllo. |
| `b1164d38`, 06:57–07:18 | Supera i controlli. Si usano le velocità del terzo tentativo, nessun taglio del piano. Il §10 congelato attribuisce il successo all'identificativo del secondo. `docs/exec-study-results.md:76–78` ha già registrato l'errore. |

Le due riparazioni seguono errori osservati. Non cambiano la regola di scelta dei modelli né la soglia. Dopo E0 l'autore accetta le cinque opzioni predefinite, partenza comune, 50% per il controllo in conferma, 1,865 bp di margine sul controllo negativo, 20 seed e prove aggiuntive per distinguere i componenti. Il commit di congelamento `40e84d4` è delle 16:07:16. Il [commento alla PR #119](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/pull/119#issuecomment-8070762873) delle 16:11:12 registra il consenso tramite l'operatore con l'account dell'autore. Nessuna review formale risulta su GitHub (`github.txt`), a differenza di `docs/exec-study-runbook.md:128–129`. Non posso autenticare il colloquio. Il consenso scritto precede il merge `453c637` delle 16:11:30 e l'avvio.

E1a è prenotato alle 16:12:15, il commit eseguito è `c5dfa52` delle 16:15:32. Il comando parte alle 16:21:16, il primo addestramento registrato alle **16:21:21**, il primo messaggio di avanzamento alle 16:24:50. Ho verificato la discendenza Git, le impronte SHA-256 di codice, protocollo, configurazione e calibrazioni, e l'assenza di modifiche fra merge e revisione nei file congelati. Non trovo decisioni prese su risultati E1a già visibili. Questa preregistrazione è interna al progetto. Il registro e i commit non escludono attività non registrate.

### Arresto ricalcolato due volte

Il §4.2 del protocollo impone un solo controllo dopo E1a. Per ciascun agente si sceglie la media più bassa sui due seed al termine dell'addestramento fra nove combinazioni valide. Basta che uno raggiunga **almeno** il 25% del risparmio della regola manuale sulla passiva per proseguire. Il 50% serve in seguito, in conferma.

`esecuzione.py` ricalcola il costo prima da `results/exec-study/selection.json` e poi dai file grezzi. Ho verificato 73 impronte, inclusi i salvataggi dei modelli. Per ogni valutazione ritrovo gli stessi 35.840 ordini (256 settimane × 7 giorni × 20 attività), quantità, prezzi di arrivo e scadenze. Il costo in bp è 10.000 volte la somma degli scarti monetari divisa per la somma dei controvalori assoluti all'arrivo. Nessuna divergenza, nessun nuovo tentativo, seed 2000000 e 2000001. Differenza massima rispetto ai punteggi registrati di 2,84×10⁻¹⁴ bp.

- Passiva 68,678269 bp, manuale 53,473729, risparmio 15,204541. Soglia 3,801135 bp. Occorre un costo medio al più di **64,877134 bp**.
- Per la sola verifica della regola, H seleziona 0,0003 e 19,5 ore, costo 69,997953, risparmio −1,319684 bp (−8,68%). F seleziona 0,0003 e 19,5 ore, costo 69,964391, risparmio −1,286122 bp (−8,46%).
- Perfino il minimo dei 36 valori singoli è 69,628245 bp. **Arresto obbligatorio** anche senza arrotondamenti. Registro chiuso dopo E1a, senza E2, E1b né apertura di conferma. Totale comprese le prove fallite 14,939 USD e 16,7852 ore GPU secondo il registro.

### Era possibile rispondere?

Il disegno avrebbe potuto confrontare le due procedure condizionatamente alle impostazioni scelte, se almeno una avesse appreso abbastanza. Il controllo positivo dà un segnale utile. Era già plausibile un **rischio elevato di arresto**. Non ho dati anteriori sufficienti per attribuirgli una probabilità o definirlo inevitabile.

- I 10 milioni di ore sono 465 aggiornamenti per addestramento, ciascuno su 128 settimane di 168 ore (9.999.360 ore). Gli esempi sono numerosi, i passaggi successivi di adattamento sono 465. Due seed e un unico punto finale per combinazione danno poca informazione sulla stabilità. I calcoli di potenza del §8 quantificano la probabilità di rilevare effetti di dimensione ipotizzata. Non stimano la probabilità di imparare ad attendere.
- Il controvalore eseguito nella prima ora è vicino a quello della regola passiva. Per guadagnare occorre rimandare per ore in presenza di rumore e di una chiusura forzata penalizzante. Non si sa quanto spesso le politiche iniziali provino un'attesa così lunga. Nel precedente ciclo 07 anche il budget triplicato lasciava entrambi sopra il costo passivo (31,80 e 32,18 contro 30,60 bp, `storia.txt`). Era un segnale di rischio su un compito diverso.
- La griglia combina solo tre tassi di apprendimento e tre orizzonti di memoria degli errori (1,6, 5,6 e 19,5 ore), con il livello alto di H fisso a 19,5. Per entrambi vince l'orizzonte più lungo disponibile. Il protocollo vietava di estenderlo. La rete, la ricompensa e l'esplorazione restano fisse. Nessuna prova preliminare mostrava che questi agenti, con quel budget, sapessero sfruttare il segnale.
- Sui dati di progetto la regola senza memoria risparmiava 5,82 bp, più di un quarto di 15,78. La media degli ultimi quattro segnali dava 8,78 bp, più della metà. Superare le soglie in valore medio è possibile anche con regole semplici. In conferma si sarebbe dovuto dimostrare statisticamente il superamento del 50%. Neppure quel successo avrebbe identificato il meccanismo della memoria o l'effetto isolato della gerarchia.

**Lettura del §13.** D è la differenza attesa di costo F meno H sulle ripetizioni previste per la conferma. La tabella di progetto lo definisce. Le righe 1929–35 e la conclusione 1955 non lo stimano, nemmeno implicitamente. Il testo dà uno scarto approssimativo rispetto alla regola passiva, evita una graduatoria e spiega l'uso doppio della validazione. “Uninformative” si riferisce al confronto. Il fallimento delle due configurazioni sul compito è esplicito, perfino nell'abstract. Non si può concludere che abbiano ignorato il segnale, perché manca il controllo con segnale indipendente. Non c'è evidenza di equivalenza, superiorità o inferiorità.

## Controlli sul paper completo

### Trenta numeri confrontati direttamente

`numeri.py` legge le righe 1715–1719 della tabella 11 e i due `per_seed.json` di `results/m1/m1-campaign-2026-12-18/` e `results/m1/replica-a9-primary/`. Ho fatto la media sui 20 record `all` per metodo, moltiplicando solo il rendimento per 100. Tutte le 30 celle corrispondono dopo arrotondamento. O indica l'originale, R la replica. L'esposizione è una frazione del patrimonio, la rotazione è per episodio.

| Metodo | Netto O (pp) | Netto R (pp) | Esposizione O | Esposizione R | Rotazione O | Rotazione R |
|---|---:|---:|---:|---:|---:|---:|
| HRL2 | −0,0331 | −0,0309 | 0,065 | 0,061 | 0,21 | 0,19 |
| HRL3 | −0,0701 | −0,0710 | 0,140 | 0,147 | 0,42 | 0,44 |
| flat | −0,0740 | −0,0746 | 0,349 | 0,349 | 0,43 | 0,43 |
| HRL2 senza ELTRA | −0,0400 | −0,0383 | 0,020 | 0,017 | 0,21 | 0,19 |
| HRL2 senza accesso a SKB | −0,0276 | −0,0285 | 0,060 | 0,055 | 0,18 | 0,18 |

### Riesecuzione dei cinque script della prima revisione

Sono copie identiche a quelle di #93. Le intestazioni originali indicano ancora `cbda581`. Ho usato il codice e i dati di `b1866e8` sulla CPU, JAX 0.12.1. `regimi.py` usa la matrice trascritta, invariata. Gli altri controlli sulle reti usano i pesi originali senza aggiornarli.

| Output in `verifica/` | Risultato attuale |
|---|---|
| `verifica_m1.txt` | 100 medie negative su 100. H1 originale +0,040908 pp. Sui 13 seed con flat sotto lo 0,1% di esposizione vale −0,002648, sui 7 sopra il 99% +0,121797. Togliendo a turno un seed, p di Holm 0,02543–0,10578, sotto 0,05 in 4 casi su 20. Raggruppamenti successivi agli esiti. Il difetto originale delle barre rimane nell'opzione v1, ampiezza logaritmica media +50,002% dopo correzione. `barre.txt` verifica entrambe le opzioni sul generatore attuale. |
| `diagnostica.txt` | 2.880 medie ricostruite. HRL2 rende −3,3124 bp con costi 4,0970. Buy-and-hold rende −20,5587 bp con costi 40,7037. Riaggiungendo i costi a ordini fissi ottengo +0,7845 e +20,1450 bp. È una scomposizione contabile. La regola di ritorno alla media perde 377,74 bp. |
| `regimi.txt` | 5,109 cambi di regime attesi in 24 ore. Conoscendo il regime corrente l'accuratezza ottimale sul regime futuro passa da 78,71% a un'ora a 32,59% a 24 ore, come la previsione costante. Log-rendimenti attesi a 24 ore al prezzo di riferimento da −5,134 a −0,377 bp, deviazioni standard 257,7–283,6 bp. Il divario 4,757 bp sui log-rendimenti non è il conto di primo ordine sui rendimenti semplici del §10.4. |
| `validazione.txt` e `nuovo.txt` | Su 4.096 finestre e 20 reti, il coefficiente di determinazione R² medio del rendimento è −0,148. Per la volatilità +0,691 aggregato, +0,576 dalla volatilità storica a 48 ore. Il 72,4% della varianza è fra scenari. R² della rete nei cinque scenari −0,033, −0,302, −0,237, −0,105, −0,145. Un R² negativo indica errore quadratico superiore a quello della media del gruppo. Nel secondo campione +0,674 aggregato e cinque medie negative, con una singola rete positiva nel base. Correggere le barre a pesi invariati cambia il 17,64% delle classificazioni negli scenari trasformati. Questo non stima l'effetto dopo nuovo addestramento. |
| `serie.txt` | I 1.642 rendimenti giornalieri del ricalcolo C1 e di D1 coincidono. Media giornaliera per 365 pari al 2,4073% contro 4,0800% dei titoli di Stato. Indice di Sharpe (rendimento medio oltre il riferimento diviso per la sua deviazione standard) annualizzato da dati giornalieri e mensili rispettivamente 1,773 e 2,442 per C1 originario, 6,272 e 2,522 dopo la sostituzione dei prezzi, −4,420 e −1,891 in eccesso sui titoli. Otto giorni pesavano il 92,20% della somma degli scarti quadratici originari. Per D1 sedici giorni di confine fra blocchi assorbono il 60,72% dei costi. |

Per il §12 ho inoltre ricalcolato le medie dei cicli dai `summary.json` (`storia.py`). Dal ciclo 02 al 05 il divario sui dati di sviluppo passa da 3,9174 a 0,3838 bp. Dal 03 al 06 passa da 2,5886 a 0,4976. In questa seconda coppia il costo di flat scende da 34,8834 a 32,2739 bp, una riduzione inferiore ai 3,7279 bp rilevanti. Cambia anche il tasso selezionato. Con riuso dei dati, replica 04 incompleta e scelta della coppia non prefissata, la parola “sensitive” è difendibile. Una spiegazione causale non lo sarebbe.

### Abstract, ordine di lettura e credibilità esterna

L'abstract inglese e quello previsto per arXiv concordano sui numeri e sulla natura degli studi. Le due stime H1 arrotondate a +0,04 pp sono corrette. Preferirei +0,041 e +0,044 per rendere leggibile il rapporto fra stime quasi ferme e decisione cambiata. Il +0,17 di H5 è relativo a una regola in perdita. Il 2,41% è una media annualizzata sui dati di sviluppo, senza dimostrazione di rendimento conseguibile. Non ho trovato una discrepanza capace di invertire una conclusione nelle tabelle verificate. Le frasi più esposte a una lettura eccessiva sono quelle indicate in N6 e N9.

Su 74 pagine il §10 inizia a pagina 44, la prima tabella dei test è a pagina 47, la replica a 52, i §§11–13 a 53, 58 e 60, la conclusione a 62. Il rischio per chi legge solo le prime pagine è attribuire alla proposta completa una validazione che manca. La guida del §1 consente di saltare alla parte empirica. Sposterei in appendice la ricostruzione estesa della v1 e le indicazioni di infrastruttura. Terrei nel testo principale tabella 6, difetto dei prezzi, replica e risultati negativi. Il §11 riguarda regole semplici su dati reali, il §12 una ricerca esplorativa, il §13 un'altra procedura su ordini imposti. Nessuno dei tre costituisce conferma esterna di M1.

### Compilazione, controlli automatici e limiti

In una copia locale pulita di `b1866e8` ho eseguito `latexmk -pdf` in `manuscript/`. PDF di **74 pagine**, 698.024 byte. Nessun errore o riferimento indefinito nel log finale. Cinque avvisi sul posizionamento di figure o tabelle e due righe poco riempite (`Underfull`, 1431 e 2036–37). `bash checks/run_all.sh` termina con codice 0, 24 controlli superati nella modalità standard con tolleranza numerica. Le ultime righe sono riportate anche in `build.txt`.

```text
ok    m1_exposure_modes
ok    hrl_search_results
ok    exec_paper
ok    exec_results
ok    e1_stats
ok    complexity
outputs identical to the committed ones
```

Ho usato solo il repository e le sue release GitHub. Non ho addestrato reti, usato GPU, rieseguito i test economici dai prezzi Binance né ricostruito la v1 privata. Ho verificato la contabilità degli ordini dai dati salvati, senza rigenerare le decisioni dai pesi. I costi GPU provengono dal registro, senza verifica delle fatture. Non posso stabilire che cosa una persona abbia letto, certificare prove locali non registrate, verificare da un archivio privato la futura disponibilità pubblica o misurare la probabilità di arresto con altri budget. Le verifiche aggiuntive sono esplorative e non introducono nuovi test confermativi.

## Come ripetere i controlli

Dalla radice del repository con i file esaminati a `b1866e8`, storia Git completa e questa cartella disponibile. Servono Bash, `gh` con accesso al progetto, TeX con `latexmk`, `pdfinfo`, Python e `uv` con gli ambienti già in cache. Il download usa solo le tre release. La copia temporanea evita di riscrivere gli output qui conservati. I file `.txt` allegati portano il nome dello script, salvo il secondo campione `nuovo.txt`. I metadati GitHub riflettono il momento della consultazione.

```bash
set -eo pipefail
export UV_OFFLINE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
v=docs/review/2026-12-26-hrl-v2-second/verifica
t=$(mktemp -d)
cp -R "$v" "$t/verifica"
v="$t/verifica"
bash "$v/github.sh" > "$t/github.txt"
bash "$v/download.sh" "$t/raw" > "$t/download.txt"
bash "$v/build.sh" "$t/clone" > "$t/build.txt" 2>&1
bash "$v/rerun.sh" "$t/raw"
py="$t/raw/venv/bin/python"
"$py" "$v/barre.py" > "$t/barre.txt"
"$py" "$v/repliche.py" "$t/raw" > "$t/repliche.txt"
"$py" "$v/esecuzione.py" "$t/raw" > "$t/esecuzione.txt"
python3 "$v/storia.py" | sed 's/[[:blank:]]*$//' > "$t/storia.txt"
python3 "$v/numeri.py" > "$t/numeri.txt"
```
