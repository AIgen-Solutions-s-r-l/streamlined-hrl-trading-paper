# Revisione scientifica della v2 di *Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading*

24 dicembre 2026 · Codex, revisione con strumenti di IA · [Versione esaminata `cbda581`](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/tree/cbda5814ad7afa311c9351762316e8c1e89669d8)

[Review in PDF](Review-HRL-v2.pdf) · [Prompt per ORACLE](PROMPT-ORACLE.md) · [Istruzioni e script](verifica/LEGGIMI.md) · [Pacchetto ZIP](Verifiche-HRL-v2.zip)

**Alessio Rocchi**  ·  *Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading: An Architectural Proposal and a Preliminary Synthetic Study*

> **Raccomandazione di revisione maggiore**
>
> Conserverei il risultato negativo. Il contributo più solido è mostrare quanto il confronto fra agenti dipenda dall’esposizione, dai costi e dalla frequenza delle decisioni. Prima della pubblicazione correggerei il simulatore e allineerei la teoria alla procedura effettivamente usata.

Le analisi aggiuntive sono esplorative e sono state definite dopo la lettura dei dati. I riferimenti di pagina indicano la versione del manoscritto compilata dal commit in esame. Per replicare i calcoli, usa una copia di `cbda581` e imposta `VER` sul percorso assoluto della cartella [verifica](verifica/) qui inclusa. Lo ZIP contiene gli stessi 15 file.

## 1. Che cosa dimostra il confronto HRL?

### Il risultato che regge alla replica

HRL2 combina un agente strategico giornaliero e un esecutore orario. HRL3 aggiunge un livello tattico. Flat decide ogni ora con un’unica rete. Ogni seed indica una diversa inizializzazione dell’esperimento.

Ho ricostruito la selezione e le statistiche delle tre campagne sintetiche M1. Nella campagna primaria **tutti e cinque i metodi appresi perdono contro la liquidità** in ciascuno dei 20 seed, sulla media degli stessi 5.120 episodi. HRL2 perde 0,033 punti percentuali in 30 giorni, flat 0,074 e HRL3 0,070. Queste medie riguardano il simulatore e le configurazioni selezionate.

| Test | HRL2 rispetto a | Differenza (pp) | p di Holm | IC 95% incrociato |
| --- | --- | ---: | ---: | ---: |
| H1 | Agente flat | +0,041 | 0,0528 | [−0,034, +0,132] |
| H2 | HRL3, non inferiorità | +0,037 | 1,17e−13 | [+0,005, +0,080] |
| H3 | HRL2 senza ELTRA | +0,007 | 0,5652 | [−0,023, +0,032] |
| H4 | HRL2 senza SKB per EOA | −0,006 | 0,0811 | [−0,0127, −0,0003] |
| H5 | Buy and hold | +0,172 | 5,04e−14 | [−0,082, +0,410] |

Tabella 6 ricalcolata. Rendimenti in punti percentuali (pp) per 30 giorni. I p derivano dai test sui seed appaiati. Gli intervalli bootstrap, senza correzione multipla, ricampionano anche gli episodi per scenario. Per H4 aggiungo una cifra per rendere leggibile il segno del limite superiore.

### Dove restringere le conclusioni

**H1 e ablazioni.** Nessuna delle tre differenze supera la soglia dopo Holm. La mancata significatività non stabilisce equivalenza. Per H1 la stima è circa un dodicesimo della soglia pratica fissata a 0,5 pp.

**H2.** La non inferiorità entro 0,25 pp è supportata. Il margine supera però di oltre tre volte la perdita media di HRL3. Anche restare interamente liquidi avrebbe battuto entrambe le gerarchie su questo campione.

**H5.** Il vantaggio rispetto a buy and hold è significativo sui percorsi fissati. Quando si ricampionano anche i percorsi, l’intervallo comprende zero. Riporterei questa precisazione già nell’abstract e nella conclusione.

Manoscritto, pp. 44-48 e 55  ·  [§10 e tabelle 6-7](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/manuscript/paper.tex#L1522-L1640)  ·  [Protocollo M1](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/docs/protocol-m1.md#L142-L173)  ·  [Dati per seed](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/results/m1/m1-campaign-2026-12-18/per_seed.json)  ·  [Ricalcolo dagli archivi](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/checks/m1_results.py).

**Verifiche della review** · [Statistiche delle tre campagne](verifica/risultati/ricostruzione_m1.txt) · [Test sui seed](verifica/risultati/seed_barre.txt)

## 2. Sette seed spiegano la media di H1

**Analisi esplorativa.** Il paper segnala che l’agente flat tende a due estremi. Separare le due situazioni rende visibile quanto cambia il confronto con HRL2.

| Esposizione media di flat | Seed | HRL2 meno flat in pp |
|---|---|---:|
| Sotto lo 0,1% | 0, 2, 3, 4, 6, 8, 9, 10, 11, 13, 16, 17, 18 | −0,00265 |
| Oltre il 99% | 1, 5, 7, 12, 14, 15, 19 | +0,1218 |

I gruppi sono definiti dopo aver osservato l’esposizione media di flat. La suddivisione descrive i dati e non identifica l’effetto causale dell’esposizione.

Le due medie ponderate per il numero di seed ricostruiscono il +0,0409 pp complessivo. Sui 20 seed flat presenta un’esposizione media del 34,9%, una posizione che nessun seed assume in media.

### I costi bastano a invertire la graduatoria contabile

| Metodo | Lordo ricostruito | Costi diretti | Netto |
| --- | ---: | ---: | ---: |
| HRL2 | +0,78 | 4,10 | −3,31 |
| Flat | +7,00 | 14,41 | −7,40 |
| Buy and hold | +20,15 | 40,70 | −20,56 |

Punti base del capitale iniziale. Si riaggiungono spread, impatto e commissioni agli ordini osservati. Gli importi sono arrotondati separatamente. Una simulazione con costi nulli potrebbe generare ordini diversi.

**Sensibilità.** Escludendo a turno un seed da tutti e cinque i confronti, il p di Holm di H1 varia fra 0,025 e 0,106. La differenza stimata resta fra +0,034 e +0,046 pp. Il giudizio sulla rilevanza economica è molto più stabile della soglia statistica.

**Richiesta.** Aggiungere una regola passiva con esposizione prefissata sui dati di validazione. Separare poi la qualità dell’esecuzione dal rendimento imponendo gli stessi ordini a tutti i metodi.

Manoscritto, pp. 46-48  ·  [Discussione dell’esposizione](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/manuscript/paper.tex#L1607-L1630)  ·  [Definizioni delle metriche](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/metrics.py#L1-L22)  ·  [Risultati primari](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/checks/m1_results.out#L22-L58).

**Verifiche della review** · [Esposizione e sensibilità](verifica/risultati/seed_barre.txt) · [Costi ricostruiti](verifica/risultati/diagnostica.txt)

## 3. Le barre sintetiche violano i limiti OHLC

Nei quattro scenari trasformati l’apertura cade quasi sempre fuori dall’intervallo fra minimo e massimo. Il problema si può dimostrare prima di addestrare qualsiasi agente.

### Un controesempio riproducibile

La funzione `apply_condition` pone l’apertura O uguale alla chiusura precedente. Se C = O(1 + r), allora H = C(1 + |r|/2) e L = C(1 − |r|/2). Per 0 < r < 1 si ha L > O. Per −1 < r < 0 si ha H < O. La costruzione esclude proprio il prezzo iniziale della barra. Con apertura a 100 e chiusura a 101 si ottengono un minimo di **100,495** e un massimo di 101,505. Il prezzo di apertura è inferiore al minimo.

### Replica delle 720 barre decisionali di ciascun episodio

| Scenario | Barre esaminate | Aperture fuori intervallo | Oltre 1 ppm |
| --- | ---: | ---: | ---: |
| Base | 737.280 | 0 | 0 |
| Rialzista | 737.280 | 737.262 | 736.536 |
| Ribassista | 737.280 | 737.280 | 736.782 |
| Laterale | 737.280 | 737.250 | 736.356 |
| Alta volatilità | 737.280 | 737.225 | 736.962 |
| **Solo trasformati** | **2.949.120** | **2.949.017** | **2.946.636** |

Replica su CPU con le chiavi del test M1. L’ultima colonna tollera uno scarto relativo di una parte per milione. La quota senza tolleranza è 99,9965% nei quattro scenari trasformati. I conteggi al limite possono variare su GPU.

### Quanto conta per il confronto

Le reti usano massimi e minimi in sette variabili, fra cui log(H/L). Le regole di riferimento si basano sulle chiusure. Estendere l’intervallo per includere O aumenta del **50,0%** l’ampiezza logaritmica media negli scenari trasformati. A parità di pesi, cambia il **17,64%** delle classificazioni di regime di ELTRA su tali scenari in validazione.

**Correzione proposta.** Imporre per ogni barra L ≤ min(O,C) e H ≥ max(O,C), aggiungere un test automatico e riaddestrare i metodi con le stesse chiavi. Conservare il risultato originale e presentare la replica corretta a fianco. La prova a pesi fissi misura sensibilità degli input. L’effetto sui rendimenti rimane ignoto.

Il difetto riguarda la geometria della barra. L’apertura non entra direttamente nella rete e questa verifica non documenta uso di informazione futura. Le serie dei prezzi di chiusura restano invariate.

Manoscritto, pp. 44-45  ·  [Generatore](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/simulator.py#L99-L122)  ·  [Variabili di ingresso](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/features.py#L44-L64)  ·  [Percorso dei dati](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/market.py#L88-L111)  ·  [Regole](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/baselines.py#L1-L14).

**Verifiche della review** · [Conteggi OHLC](verifica/risultati/seed_barre.txt) · [Sensibilità di ELTRA](verifica/risultati/validazione.txt)

## 4. Che cosa prevede davvero ELTRA?

**Analisi esplorativa.** Il §3.1 dichiara che le metriche predittive sono rimaste negli archivi. Ho letto i risultati dei 20 encoder e ricalcolato le previsioni sulle stesse 4.096 finestre di validazione.

### La volatilità aggregata nasconde cinque risultati negativi

Nei log, l’R² medio del rendimento a 24 ore è **−0,148**. Tutti i 20 modelli hanno R² negativo. Per la volatilità futura l’R² medio aggregato è **+0,691**, superiore a una stima basata sulle ultime 48 ore (+0,576). La lettura cambia quando si tiene fisso lo scenario.

| Scenario | Finestre | R² rendimento | R² volatilità | R² vol. nuovo campione |
| --- | ---: | ---: | ---: | ---: |
| Base | 805 | −0,254 | −0,033 | −0,031 |
| Rialzista | 827 | −0,010 | −0,302 | −0,226 |
| Ribassista | 865 | −0,029 | −0,237 | −0,242 |
| Laterale | 775 | −0,008 | −0,105 | −0,160 |
| Alta volatilità | 824 | −0,094 | −0,145 | −0,171 |
| **Aggregato** | **4.096** | **−0,148** | **+0,691** | **+0,674** |

Medie degli R² individuali su CPU. La colonna finale usa altri 512 percorsi sintetici e 4.096 finestre, chiave JAX 20261224. Le numerosità indicate valgono per la validazione originale. Le finestre possono sovrapporsi. Il nuovo campione usa lo stesso simulatore ed è esplorativo. Per ciascun modello calcolo 1 meno il rapporto fra la somma degli errori al quadrato e la somma dei quadrati degli scarti dalla media osservata nel gruppo. Riporto poi la media degli R² dei 20 modelli.

Il **72,4%** della variabilità della volatilità futura si trova fra le cinque medie di scenario. In validazione, nessuno dei 20 modelli batte la media campionaria interna in alcuno scenario. Il secondo campione conferma il segno delle cinque medie di R². Le medie di gruppo usano informazioni a posteriori e servono qui a separare le fonti della variabilità.

**Sensibilità alle barre.** Con la modifica minima descritta nella sezione 3, senza riaddestrare, l’R² aggregato sulla volatilità scende a +0,587 e quello sul rendimento a −0,209. Gli input modificati escono dalla distribuzione di addestramento. Questi valori non stimano le prestazioni dopo un nuovo addestramento.

### Regime corrente e previsione a un giorno

ELTRA identifica il regime corrente nel **44,35%** delle finestre, rispetto al 32,15% della classe maggioritaria. La matrice oraria del paper implica però 5,11 cambi attesi fra due decisioni dello SPA, in condizioni stazionarie. A 24 ore, la classe più probabile è sempre quella ribassista, anche conoscendo lo stato iniziale esatto. L’accuratezza a regime coincide così con il 32,59% della regola costante.

**Richiesta.** Pubblicare le metriche per scenario insieme a quelle aggregate e distinguere la classificazione corrente dalla previsione. Il confronto H3 sostituisce tutte le uscite di ELTRA con 50 variabili grezze. Non separa il contributo di ciascuna uscita.

Manoscritto, pp. 5 e 20  ·  [§3.1](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/manuscript/paper.tex#L141-L148)  ·  [Campionamento](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/run_campaign.py#L220-L226)  ·  [Metriche ELTRA](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/eltra.py#L257-L266)  ·  [Matrice di transizione](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/config.py#L38-L58).

**Verifiche della review** · [Metriche archiviate](verifica/risultati/diagnostica.txt) · [Validazione](verifica/risultati/validazione.txt) · [Campione aggiuntivo](verifica/risultati/campione_aggiuntivo.txt) · [Dinamica dei regimi](verifica/risultati/regimi.txt)

## 5. Un passo in più nella ricompensa

Le equazioni (12) e (44) contano un numero diverso di ricompense per la stessa direttiva. Il codice M1 applica una terza convenzione che va dichiarata nel metodo.

### 1. Correggere l’equazione (12) a pagina 12

Posto D = min(τ, T), il §4.2 somma da t = 0 fino a D incluso. Se D = 1 incassa R(1) e anche γR(2). Il §9.3, a pagina 34, attribuisce correttamente alla direttiva una sola transizione. Se D = T, l’ipotesi di integrabilità arriva solo a T, mentre la (12) richiede anche il termine successivo.

**Modifica proposta.** Definire $D = \min(\tau_\epsilon,T)$ e usare nella (12) il ritorno della singola direttiva

$$
\sum_{t=0}^{D-1}\gamma^t R_{\mathrm{SPA},t+1}.
$$

Nella ricorsione (44) mantenere il termine di continuazione $\gamma^D V(s_D)$. Esplicitare come avanza il tempo quando il target è già raggiunto e includere la scadenza fra le condizioni di termine.

### 2. Distinguere le informazioni degli agenti da quelle del simulatore

La filtrazione disponibile del §4.2 include gli stati di regime, che il testo tratta anche come latenti. Definire la storia osservabile dai singoli agenti come un sottoinsieme dell’informazione del simulatore e vincolare le azioni a quella storia. Il codice separa le etichette dalle osservazioni. La contraddizione è formale.

### 3. Descrivere il modello che ha prodotto le tabelle 6 e 7

**Decisioni.** In M1 lo SPA agisce ogni 24 ore, anche se l’ordine finisce prima. Il livello tattico di HRL3 agisce ogni 4 ore. Le ricompense orarie sono sommate senza sconto interno al blocco, poi il valore successivo viene scontato di K passi. La differenza fra 1 e γ elevato a 23 è circa l’1,14% del peso dell’ultima ricompensa.

**Obiettivo.** La ricompensa oraria è il rendimento netto meno (0,1 × CVaR al 95% + 0,01 × drawdown) / 24. Il CVaR usa le ultime 168 perdite orarie, con storico inizializzato a zero. La tabella 7 misura invece la coda delle perdite fra episodi. I §§4.2 e 9.3 riportano penalità diverse. Riunire le definizioni in una tabella con una colonna dedicata all’implementazione.

**Vincoli.** Lo SPA sceglie peso e urgenza su un solo asset. L’esecutore usa ordini a mercato e completa il residuo alla scadenza, salvo tolleranza. Il vincolo [0,1] si applica al target prima dei costi. Buy and hold compra con tutto il capitale e le spese rendono negativa la cassa, con esposizione media 1,004. Precisare questa convenzione e il trattamento del finanziamento.

**Attribuzione.** Il confronto H1 cambia anche la rappresentazione degli input, la cadenza e la capacità del modello. Includendo ELTRA, HRL2 ha 140.880 parametri contro 32.899 per flat. A parità di passi ambientali il costo stimato di addestramento differisce di circa cinque volte. H1 confronta pertanto sistemi completi. Per misurare il contributo della sola gerarchia occorrono controlli aggiuntivi.

[Eq. (12)](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/manuscript/paper.tex#L373-L414)  ·  [Eq. (44)](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/manuscript/paper.tex#L1115-L1122)  ·  [Scelte implementative](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/docs/decisions/M1.md#L130-L204)  ·  [Esecuzione](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/execution.py#L76-L95)  ·  [Agenti](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/arms.py#L288-L370).

Riferimento per la durata delle opzioni  ·  [Sutton, Precup e Singh (1999), equazioni 6-8](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf#page=9).

## 6. Lo Sharpe dipende dalla frequenza

**Analisi esplorativa.** Il carry BTC/ETH rende il 2,41% annuo contro il 4,08% del riferimento in Treasury bill. Questo divario è il risultato più informativo del §11. Lo Sharpe di 6,27 richiede più contesto.

### La stessa serie su 1.642 giorni e su 54 mesi

| Serie e benchmark | SR giornaliero × √365 | SR mensile × √12 |
| --- | ---: | ---: |
| C1 con ultimo prezzo disponibile, contro zero | 1,773 | 2,442 |
| C1 con prezzi sostitutivi, contro zero | 6,272 | 2,522 |
| D1 con prezzi sostitutivi, oltre i Treasury bill | −4,420 | −1,891 |

Per ogni frequenza, media divisa per deviazione standard campionaria e moltiplicata per la radice del numero di periodi annui. Per i mesi compongo separatamente i rendimenti del portafoglio e del benchmark, poi sottraggo i due risultati. Ai valori mensili non applico le soglie preregistrate sui dati giornalieri.

**Prezzi mancanti.** Quattro giornate con vuoti di quotazione e i quattro giorni successivi spiegano il 92,2% della somma degli scarti quadratici della serie C1 originaria, contro l’1,7% dopo la sostituzione. I bruschi movimenti di segno opposto si compensano in larga parte su orizzonti più lunghi. La correzione HAC a 21 ritardi riguarda l’incertezza della stima giornaliera. La costante di annualizzazione resta invariata.

**Riavvii semestrali.** Il portafoglio chiude le posizioni alla fine di ogni blocco e riparte da un milione di USDT. I 16 giorni ai lati degli otto confini interni concentrano il 60,7% dei costi della serie D1, circa 0,391 dei 0,643 pp annui. È un’attribuzione per data. Una simulazione continua permetterebbe di stimare il risparmio effettivo. Anche riaggiungendo tutte le spese sugli stessi ordini, il rendimento resta sotto il benchmark.

### Che cosa si può concludere dai 17 tentativi

Ho verificato che C1 corretto e D1 coincidono in tutti i 1.642 rendimenti giornalieri netti. Presenterei il disegno come **16 regole distinte e una rianalisi**. Il protocollo E5 esplicita già il riuso e anticipa il segno del risultato. Applicando i Treasury bill a tutte le regole, il miglior Sharpe giornaliero scalato diventa 0,405 per T09.

**Benchmark comune.** Il calcolo del Deflated Sharpe Ratio di E5 combina 16 Sharpe rispetto a zero e uno rispetto ai Treasury bill. Ricalcolando tutti e 17 rispetto ai Treasury bill, il riferimento annualizzato SR0 passa da 2,279 a 3,138. La decisione su D1 resta negativa. Riporterei questa sensibilità accanto alla specifica preregistrata.

Il testo segnala correttamente la selezione adattiva sui medesimi dati di sviluppo, le verifiche post hoc e l’assenza di controllo globale al 5%. L’audit sul basis dei futures è un filtro di fattibilità. Nessun test su questi dati misura la superiorità di HRL2. Sposterei il §11 in appendice o in un lavoro autonomo sul benchmark economico.

**Fonti dei dati.** [Binance Vision](https://data.binance.vision/), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). AIgen Solutions S.r.l. ha elaborato i dati di origine. Questa review aggrega i rendimenti mensili e ricalcola gli indicatori dai registri. Le cifre derivate sono soggette alla medesima licenza, per uso non commerciale. Si vedano i [crediti e le condizioni del repository](../../BINANCE-NOTICE.md).

Manoscritto, pp. 48-53  ·  [Tabelle 8-9](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/manuscript/paper.tex#L1645-L1714)  ·  [Protocollo E5](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/docs/protocol-real-e5.md#L22-L53)  ·  [Chiusure dei blocchi](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/edge/e5.py#L438-L443)  ·  [HAC](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/checks/e1_stats.py#L44-L63)  ·  [DSR](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/checks/e5_stats.py#L219-L235)  ·  [Lo (2002), The Statistics of Sharpe Ratios](https://rpc.cfainstitute.org/research/financial-analysts-journal/2002/the-statistics-of-sharpe-ratios).

**Verifiche della review** · [Confronti di frequenza e benchmark](verifica/risultati/serie.txt)

## 7. La domanda da mettere al centro

A parità di ordine, informazione e budget, quando una gerarchia esegue meglio di un agente flat? Questa domanda collega il problema di esposizione di M1 alla ricerca esplorativa del §12.

### Il risultato metodologico più interessante è a pagina 54

Nel compito esplorativo di esecuzione del §12, cambiando la scala temporale della stima del vantaggio a parità di ritmo iniziale, il divario scende da **3,92 a 0,38 punti base**. Fra i cicli 02 e 05 il costo di flat scende da 36,33 a 32,25 pb, quello della gerarchia da 32,41 a 31,86. La regola passiva costa 30,60 pb. Sommari e registri consentono di ricostruire il confronto. La replica è incompleta e non c’è stata conferma. Nell’altra coppia di cicli, 03 e 06, il miglioramento di flat è 2,61 pb e resta sotto la soglia di 3,73 pb. Sostituirei la spiegazione causale con “risultato sensibile alla scala temporale”.

Anche in M1 una scelta comune produce orizzonti diversi. Con γ = 0,9995 per ora e λ = 0,95 per decisione, nella stima del vantaggio (GAE) un residuo dopo 24 ore pesa **0,289 per flat, 0,726 per il livello tattico e 0,939 per lo SPA**, in assenza di terminazione. Questo calcolo motiva una verifica di sensibilità. Non attribuisce a λ i risultati di M1.

### Tre interventi prima della pubblicazione

**Definire il contributo.** [Wang et al. (2021)](https://cdn.aaai.org/ojs/16142/16142-13-19636-1-2-20210518.pdf) separano già allocazione ed esecuzione e preaddestrano la politica di basso livello. Il §2 riconosce la precedenza dell’idea gerarchica. Metterei in primo piano la diagnosi sperimentale, ridurrei l’abstract da oltre 500 a circa 200 parole e anticiperei il confronto M1, che oggi inizia a pagina 44 di 66. Sposterei la cronologia della v1 e le stime infrastrutturali in un supplemento.

**Isolare l’effetto.** Per la nuova replica usare barre coerenti, un controllo positivo con segnale sintetico noto e una versione priva di segnale. Confrontare anche flat con ELTRA e una gerarchia con esecuzione fissa. Pareggiare l’informazione, dichiarare il costo di calcolo e selezionare la scala GAE con pari budget su validazione. Fissare prima del test margine pratico, ordini, seed e percorsi nuovi.

**Precisare la provenienza.** L’emendamento A1 descrive una prova di temporizzazione prima del congelamento, con test eseguito per errore e risultati dichiarati eliminati senza lettura. Citarla accanto a “evaluated once”. Non ho evidenza di selezione sui risultati. Durante la review il repository era privato e la release M1 risultava preliminare. Allineare il §9.7 alla visibilità effettiva prima di diffondere il PDF.

**Punto di forza da conservare.** La separazione fra ipotesi e analisi esplorative, la tracciabilità delle modifiche e la disponibilità degli esperimenti falliti rendono il lavoro verificabile. Sono anche il motivo per cui questi risultati negativi possono essere utili ad altri ricercatori.

### Perimetro delle verifiche

Ho ricompilato le 66 pagine e rieseguito i 15 gruppi di controlli. Tutti i gruppi sono terminati, ma quattro file differiscono nei residui numerici. Ho ricalcolato le statistiche Binance dai registri. Restano esclusi nuovo training, replica dai dati grezzi Binance e misure GPU.

La selezione delle configurazioni e i risultati per seed coincidono byte per byte nelle tre campagne. In `analysis.json` lo scarto assoluto massimo è 2,22 × 10<sup>−16</sup>. Il confronto testuale di `checks/run_all.sh` segnala differenze, documentate nel [diff integrale](verifica/risultati/differenze_controlli.diff).

[M1, emendamento A1](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/docs/protocol-m1.md#L252-L259)  ·  [Registro del §12](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/docs/hrl-search-results.md#L184-L219)  ·  [Implementazione GAE](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/experiments/m1/m1/ppo.py#L34-L59)  ·  [Schulman et al. (2016), eq. 16](https://arxiv.org/pdf/1506.02438#page=5)  ·  [Stato del rilascio](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/cbda5814ad7afa311c9351762316e8c1e89669d8/docs/release-checklist.md#L36-L64).

**Verifiche della review** · [Esito dei controlli](verifica/risultati/controlli.txt)
