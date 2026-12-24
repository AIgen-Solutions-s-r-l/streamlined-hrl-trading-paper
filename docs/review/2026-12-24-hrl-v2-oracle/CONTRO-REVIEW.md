# Contro-review di ORACLE alla revisione Codex del 24/12/2026 (PR #93)

Versione esaminata: `cbda581` (il ramo `v2` non è cambiato da allora). Nessuna modifica al repository, nessun training, nessuna spesa GPU.
Tutti i calcoli sono stati rifatti su CPU (nodo s04, JAX 0.12.1) in una copia separata. Script e output: questa cartella. La review di Codex è nella PR #93 (ramo `codex/hrl-v2-review-2026-12-24`, cartella `docs/review/2026-12-24-hrl-v2/`); gli script `r1_check.py` e `r4_check.py` si lanciano dalla radice del repository con l'ambiente di `experiments/m1` (il secondo vuole anche l'archivio primario della release M1 e la cartella `verifica/` della review).

## Giudizio

**La versione `cbda581` non è pubblicabile. Concordo con la revisione maggiore.** Nessuno dei sette rilievi è sbagliato nei numeri: li ho riprodotti tutti.
Dissento su un punto di peso: l'effetto atteso del difetto sulle barre (R1) è piccolo, e lo mostro sotto. Il problema più serio è un altro, e la review lo
sfiora soltanto: **nel simulatore di M1 non c'è quasi nulla da prevedere dentro uno scenario**, quindi il confronto fra architetture è valido come eseguito ma
quasi non informativo sull'architettura (R4, mia verifica aggiuntiva).

## Cosa ho rieseguito

| Script | Esito |
|---|---|
| `serie.py`, `diagnostica.py` (della review) | output identico al carattere |
| `verifica_m1.py` | statistiche identiche; conteggi OHLC 2.949.012 contro 2.949.017 su 2.949.120 (5 barre al limite dell'arrotondamento) |
| `regimi.py`, `validazione.py`, `validazione.py --nuovo` | identici entro 1e-5 |
| `r1_check.py` (mio) | effetto del difetto sugli ingressi delle reti, per scenario; controllo delle barre del simulatore XL |
| `r4_check.py` (mio) | tentativo di smentire R4: correlazione e R² dopo ricalibrazione dentro ogni scenario |

Non rieseguiti: training, backtest dai dati grezzi Binance, misure GPU.

## R1 – Barre OHLC: difetto confermato, impatto in parte contestato

- **Il difetto è reale ed è dimostrabile a mano.** `experiments/m1/m1/simulator.py:99-122`: O' = C'_{t-1}, H' = C'(1+|r|/2), L' = C'(1−|r|/2). Per 0 < r < 1 si ha L' = O'(1+r)(1−r/2) > O'.
- **Origine.** È la trasformazione degli scenari della v1, che ho portato in JAX senza un test sugli invarianti di barra. La docstring la descrive, e `features.py:7` dice che l'apertura non è usata. L'omissione del test è mia.
- **Cosa cambia negli ingressi (mio controllo).** La correzione minima cambia 7 variabili su 50 (indici 1, 2, 3, 39-42: log(H/L), log(H/C), log(C/L) e quattro medie mobili). Negli scenari trasformati H e L sono una **funzione esatta del rendimento della barra**, prima e dopo la correzione (errore massimo 2e-7; correlazione fra log(H/L) e |r| da 0,99996 a 1,00000). Il rendimento è già la variabile 0. La correzione è quindi una riparametrizzazione (×1,5) di variabili ridondanti: l'insieme informativo non cambia.
- **Cosa non cambia affatto.** Chiusure, costi, regole di riferimento, buy and hold e cash usano solo le chiusure. Il simulatore XL del §12 non ha il difetto (0 violazioni su 612.864 barre).
- **Il 17,64%** di classificazioni cambiate è riprodotto, ma è un effetto fuori distribuzione a pesi congelati, come la review stessa dice. Non stima cosa succede dopo un riaddestramento.
- **Impatto.** Riguarda tutti i metodi appresi in 4 scenari su 5, nelle tre campagne. Mi aspetto un effetto dell'ordine del rumore fra seed. Non posso dimostrarlo senza riaddestrare.
- **Intervento.** Correzione dietro un'opzione, test L ≤ min(O,C) ≤ max(O,C) ≤ H su tutti gli scenari, controllo che le chiusure restino identiche, replica affiancata.
- **Criterio.** Test verdi; replica riportata accanto all'originale qualunque sia l'esito.

## R2 – Teoria e implementazione: confermato

- **Eq. (12)** somma da t = 0 a τ∧T incluso: D+1 ricompense. **Eq. (44)** somma da 0 a τ−1: D ricompense. Con D = 1 la (12) conta R₁ + γR₂. Con D = T chiede R_{T+1}, oltre l'orizzonte. Con target già raggiunto (τ = 0) la (44) degenera in V = V: serve la convenzione τ ≥ 1.
- Nella v2 avevo corretto lo stesso errore nella (44) e l'ho lasciato nella (12). Errore mio.
- **Filtrazione** (`paper.tex:373`): include gli stati di regime, che poche righe dopo sono latenti. Confermato.
- **Implementazione**, verificata nel codice: cadenze fisse 24/4/1 h (`arms.py:16`, `config.py:137-138`); ricompense sommate senza sconto nel blocco e γ^K alla continuazione (`arms.py:431`); penalità (0,1·CVaR + 0,01·DD)/24 con CVaR sulle ultime 168 perdite orarie e buffer a zero (`execution.py:17-19, 93`); buy and hold compra v0/close e i costi rendono la cassa negativa (`baselines.py:31`, peso 1,004).
- **Solo descrizione:** sconto nel blocco (1,14%), definizione del CVaR, cassa negativa. **Cambia l'obiettivo rispetto alla teoria:** lo SPA decide a orologio fisso e non alla terminazione dell'opzione; i pesi di rischio dei §§4.2 e 9.3 non sono quelli di M1. Nessun numero di M1 cambia.

## R3 – Interpretazione di H1, H2, H5: confermato, in buona parte già nel corpo del paper

- Riprodotti: 100 rendimenti negativi su 100; H1 +0,0409 pp, Holm 0,0528; 7 seed +0,1218 pp e 13 seed −0,00265 pp; escludendo un seed il p va da 0,025 a 0,106.
- Il paper dice già che le differenze seguono l'esposizione (r = −0,93), che H2 è fra politiche vicine al cash e che il bootstrap di H5 contiene zero (`paper.tex:1620-1629`).
- Manca: la bimodalità di flat (0% o 100%; la media 34,9% non descrive nessun seed), la precisazione su H5 nell'abstract, e che H1 confronta sistemi interi (140.880 contro 32.899 parametri).

## R4 – ELTRA: confermato, e più grave di come lo pone la review

- Riprodotti: R² del rendimento −0,148 (0 encoder su 20 positivi); volatilità +0,691 aggregato, da −0,03 a −0,30 dentro ogni scenario; 72,4% della varianza fra scenari.
- **Ho provato a smentirlo.** Ipotesi: l'R² negativo dentro lo scenario è un errore di livello, non di ordinamento. Risultato: la correlazione fra previsione e volatilità futura dentro lo scenario è fra +0,015 e +0,105, e l'R² dopo ricalibrazione affine è al massimo 0,011. Non è un errore di livello.
- **La causa è il simulatore.** Conoscere il vero regime corrente spiega solo dall'1,0% al 3,2% della varianza della volatilità a 24 ore dentro uno scenario (5,1 cambi di regime attesi in 24 ore). Anche la stima storica a 48 ore non fa meglio.
- **Conseguenza.** In questo ambiente H3 e H4 non potevano mostrare un beneficio di ELTRA: il test è poco informativo, non solo "non significativo". ELTRA riconosce lo scenario (la scala di volatilità), non prevede.

## R5 – Scala temporale della GAE: confermato; accolgo la riformulazione

- Pesi a 24 ore riprodotti: 0,289 (flat), 0,726 (tattico), 0,939 (SPA). `ppo.py:34-48`, `arms.py:431`. La sezione M1 del paper non lo dice.
- Cicli: 02→05 flat 36,33→32,25, gerarchia 32,41→31,86, divario 3,92→0,38; 03→06 flat 34,88→32,27 (2,61, sotto 3,73); regola passiva 30,60.
- "Traced to" va sostituito con "sensitive to the time scale". La diagnosi era mia; la replica è rimasta incompleta e il piano non diceva quale coppia decide.

## R6 – Dati reali: confermato; alcune parti sono già nel paper

- Identico al carattere: C1 corretto e D1 coincidono su 1.642 giorni; 2,41% contro 4,08%; Sharpe 6,27 giornaliero contro 2,52 mensile; 92,2% degli scarti quadratici in 8 giorni; 60,7% dei costi ai confini dei blocchi; SR0 2,279 contro 3,138.
- Già nel paper: "17 trials of 16 distinct rules" e 6,27 dichiarato post hoc. Mancano: Sharpe mensile, costo dei riavvii, sensibilità a benchmark comune. La decisione su D1 non cambia.

## R7 – Trasparenza e struttura: confermato

- "evaluated once" (`paper.tex:1541`) senza l'emendamento A1 (`protocol-m1.md:252-259`). Aggiungo: anche i 3 pod della fase B andati in timeout vanno citati lì.
- §9.7 e README dicono "pubblico" mentre il repo è privato: stato pre-rilascio voluto, ma il rilievo è giusto.
- Controlli: la review trova 4 file diversi nei residui (~1e-16); io ne avevo trovati 3 su un altro host. Serve un confronto con tolleranza.
- Abstract: 524 parole, confermato.

## Oltre la review: tre critiche al mio lavoro

1. **Simulatore poco informativo.** Avrei dovuto misurare cosa è prevedibile prima di congelare il protocollo. È il limite principale di M1.
2. **Nessun test di coerenza sui dati generati.** Ho verificato l'equivalenza statistica con la v1, non la sanità delle barre.
3. **"Non si sa quanto una politica possa guadagnare".** `regimi.py` della review dà un calcolo verificabile: nello scenario base, al prezzo di riferimento, il log-rendimento atteso a 24 ore dato il vero regime è fra −5,1 e −0,4 pb, con deviazione standard di 260-284 pb. Un controllo CPU può trasformarlo in un'affermazione delimitata.

## Frasi proposte (inglese)

**Abstract, nucleo:**
"In a preregistered comparison on a synthetic regime-switching simulator, no learned agent beat holding cash, and the two-level hierarchy did not differ significantly from a flat agent (+0.04 pp per 30 days, Holm-adjusted p = 0.053). The differences between arms follow their exposure: the flat agent ended either in cash or fully invested, depending on the seed. The simulator offers almost nothing to predict within a scenario, so this comparison says little about the architecture."

**Limiti:**
"In four of the five scenarios the simulator inherited from v1 produced bars whose open lies outside the high-low range. The affected inputs are exact functions of the bar's return, which the agents also observe; a replication on consistent bars is reported next to the original."
"The advantage estimator used the same λ per decision at every level, so a residual 24 hours ahead weighs 0.29 for the flat agent and 0.94 for the strategic agent. The comparison is therefore between complete systems, not between hierarchies alone."

**Conclusione:**
"What this paper can support today is negative and narrow: in this simulator, under these costs, staying out of the market was better than every learned policy, and the exploratory search of Section 12 found a difference that is sensitive to the time scale of the advantage estimator, without a confirmation."

## Correzioni per priorità

1. Eq. (12), filtrazione e tabella teoria/implementazione (R2).
2. Correzione delle barre, test sugli invarianti, replica affiancata (R1).
3. Metriche di ELTRA per scenario nel paper e limite "simulatore poco informativo" (R4).
4. Abstract a circa 200 parole, con H1, H5 e l'esposizione (R3, R7).
5. Limite sulla scala GAE in M1; "sensitive to" nel §12 (R5).
6. A1 accanto a "evaluated once"; §9.7 allineato alla visibilità reale (R7).
7. Sharpe mensile, benchmark comune, riavvii semestrali (R6).
8. Tolleranza nei confronti di `checks/run_all.sh` (R7).

## Esperimenti da ripetere e costi

| Esperimento | Cosa misura | Costo stimato | Base della stima |
|---|---|---|---|
| A. Replica della campagna primaria M1 su barre coerenti, stesse chiavi, 20 seed | se H1-H5 cambiano | 8-10 USD, circa 1,5 ore | `docs/m1-sizing.md` §4b: 6,5-7 ore-GPU a 0,89 USD, più avvio dei pod |
| B. Anche le due campagne a costi 0,5× e 2× | sensibilità ai costi | 25-30 USD in tutto | le tre campagne originali erano costate circa 20 USD |
| C. Nuovo studio di sola esecuzione, con ordini, informazione e budget pareggiati | la domanda del §7 della review | 60-150 USD | 7-8 USD per ciclo misurati nel §12; griglia tasso × orologio più 20-60 seed |

Consiglio A. B solo se A cambia qualcosa. C non per questo paper.

## Piano

1. **Decisioni dell'autore:** portata della replica (A, A+B, nessuna); spostare o no il §11 in appendice.
2. **Testo (costo zero):** punti 1, 3-7 sopra.
3. **CPU:** correzione delle barre dietro opzione, test, script delle diagnostiche ELTRA e del limite per regime, tolleranza nei controlli.
4. **GPU (solo dopo approvazione):** emendamento A9 al protocollo M1 scritto prima del lancio, poi la replica.
5. **Nuova revisione di Codex e lettura dell'autore**, poi il rilascio.

## Decisione dell'autore (24/12/2026, sera)

Letto questo rapporto, l'autore ha deciso di procedere con A, B e C: replica delle tre campagne M1 su barre coerenti e un nuovo studio di sola
esecuzione con ordini, informazione e budget pareggiati, oltre alle correzioni al testo e al lavoro su CPU. La pubblicazione resta ferma fino a una
sua nuova approvazione.
