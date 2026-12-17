```text
REVISION PLAN v2.0 — ADVERSARIAL REVIEW
Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading:
Architecture Simplification and Empirical Validation
Alessio Rocchi — AlphaPulse Research
Manoscritto di riferimento: SSRN 5458097, 8 settembre 2025, 42 pagine.
Revisione del 17 dicembre 2026
=======================================================================

OBIETTIVO E PERIMETRO

Produrre una v2 scientificamente coerente, verificabile e riproducibile.
Non ottimizzare per ottenere risultati positivi: correggere gli errori,
rieseguire gli esperimenti necessari e pubblicare anche risultati nulli
o contrari alle ipotesi. La revisione riguarda il PDF, non il repository:
non sono stati eseguiti gli esperimenti né verificati esternamente i riferimenti.
Le pagine indicate si riferiscono alla v1. Le proposte sperimentali sono
raccomandazioni per la v2, non risultati già ottenuti.

PRIORITÀ: P0 = errore o claim centrale non supportato; P1 = revisione
metodologica sostanziale; P2 = chiarezza, riproducibilità ed editing.

=======================================================================
M1 [P0] — VALIDAZIONE DELL'ARCHITETTURA HRL ASSENTE
Riferimenti: abstract; pp. 4–6, 28–34; sezioni 3, 9.4–9.6, 10.

Problema: la v1 propone ELTRA + SPA + EOA e attribuisce benefici alla
rimozione del livello tattico. Tuttavia, le sezioni 9.5 e 9.6 dichiarano
che il prototipo HRL non era pienamente operativo. Le evidenze riportate
riguardano sei strategie baseline, non un confronto fra architetture HRL.
Non dimostrano né la superiorità della gerarchia semplificata né il
mantenimento della qualità decisionale o la riduzione del credit assignment.

Azioni:
- Implementare e addestrare realmente ELTRA, SPA ed EOA.
- Confrontare architettura a due livelli, variante a tre livelli con
  componente tattica, agente flat RL e baseline non-RL già presenti.
- Congelare split, metriche, budget di tuning e regole decisionali prima
  della valutazione finale. Usare scenari e seed appaiati fra metodi.
- Misurare return netto, drawdown, CVaR, turnover, implementation shortfall,
  latenza, costo di training/inferenza e overhead di coordinazione.
- Separare ablation di ELTRA, SKB e livello tattico. Documentare capacità
  parametrica e budget di calcolo; evitare confronti sbilanciati.
- Se si sostiene equivalenza prestazionale, fissare un margine di
  non-inferiorità motivato a priori; un risultato non significativo non
  dimostra equivalenza. Se il confronto fallisce, ridimensionare i claim.

Accettazione: tabella comparativa con risultati per seed e intervalli
appropriati; nessun claim di efficacia HRL fondato sulle sole baseline.
Se l'HRL resta incompleto, riposizionare titolo, abstract e conclusioni
come proposta architetturale e studio preliminare delle baseline.

=======================================================================
M2 [P0] — NUMERO DI REGIMI INCOERENTE
Riferimenti: p. 7 eq. (4); p. 14 eq. (19–20); p. 16 §6.4;
pp. 24, 26 e 33 eq. (64).

Problema: ELTRA definisce sei stati trend-volatilità; il simulatore e
l'HMM sono descritti con cinque stati, mentre Q è una matrice 6x6.
La differenza potrebbe essere intenzionale fra stati latenti e classi
predette, ma manca una mappatura esplicita e la Q non coincide con la
cardinalità dichiarata del processo R_t.

Rettifica della review precedente: le sei somme di riga di Q sono tutte
zero. Non esiste l'errore di somma inizialmente ipotizzato.

Azioni:
- Recuperare la configurazione effettivamente utilizzata dal simulatore.
- Distinguere stati latenti, stati HMM e classi ELTRA; documentare mapping.
- Verificare dimensioni, diagonali non positive, off-diagonali non negative,
  somme di riga nulle e unità temporali del generatore.
- Verificare P(dt)=exp(Q*dt), oppure documentare l'approssimazione usata.
- Allineare eq. (19) e (63) sul supporto dei salti e sulla compensazione.
- Se il codice differisce dal paper, stabilire quale versione ha prodotto
  gli artefatti; rieseguire gli esperimenti se cambia il simulatore.

Accettazione: configurazione unica o mapping formalizzato, test automatici
sul generatore, statistiche dei regimi rigenerate dal codice congelato.

=======================================================================
M3 [P0] — DERIVAZIONE ALMGREN–CHRISS ERRATA
Riferimenti: pp. 40–42, appendice C, eq. (79–85), pseudocodice C.3.

Problema: con v_t=x_t-x_(t+1), x_0=X_0, x_T=0, vale:

  2*x_t*v_t = x_t^2 - x_(t+1)^2 + v_t^2
  sum(x_t*v_t) = (X_0^2 + sum(v_t^2))/2

Quindi l'obiettivo della eq. (80) equivale a:

  J = kappa_p*X_0^2/2
      + (eta+kappa_p/2)*sum(v_t^2)
      + phi*sigma^2*sum(x_t^2).

Per phi=0 e eta+kappa_p/2>0 il minimo è v_t=X_0/T, anche con
impatto permanente positivo. La traiettoria front-loaded del caso B
non è ottimale per la funzione obiettivo dichiarata.
Per phi>0, posto a=eta+kappa_p/2, la condizione interna è:

  x_(t+1)-2*(1+phi*sigma^2/(2*a))*x_t+x_(t-1)=0.

Questa correzione vale per la discretizzazione specifica del paper;
se si adotta un'altra convenzione di impatto, derivarla separatamente.

Azioni:
- Rederivare eq. (81), correggere C.1, C.2, C.3 e ogni richiamo.
- Caso B corretto con parametri v1 e phi=0: cinque ordini da 20.000;
  costo temporaneo 2.000; permanente 3.000; totale 5.000;
  varianza 5,5e9 secondo il modello dichiarato.
- Aggiungere caso phi>0 con confronto numerico contro un solver QP.
- Verificare costo, gradienti, condizioni al contorno, monotonicità,
  conservazione della quantità e limite risk-neutral.
- Non mantenere il vecchio esempio come benchmark ottimale.

Accettazione: derivazione analitica e solver numerico concordano entro
una tolleranza dichiarata; esempi e pseudocodice generati dai test.

=======================================================================
M4 [P0/P1] — SIGNIFICATIVITÀ E POWER ANALYSIS
Riferimenti: p. 15 eq. (21–23); pp. 28–32, sezioni 9.4–9.6.

Problema: §9.5 ammette l'assenza di test formali, mentre §9.6 rivendica
risultati statisticamente significativi e intervalli di confidenza.
La power analysis combina volatilità annualizzata e osservazioni orarie
senza una giustificazione temporale o correzione per dipendenza seriale.
720/1568 è una frazione della numerosità prevista, non la potenza.
Le famiglie di confronti da 120 e 72 test non sono riconciliate; 6x12
non rappresenta automaticamente tutte le coppie fra sei strategie.

Azioni:
- Rimuovere i claim di significatività non dimostrati.
- Definire endpoint primario, effetto minimo rilevante, unità statistica,
  ipotesi nulla, alternativa e famiglia di test prima del nuovo test.
- Trattare le traiettorie/seed appaiati come unità, non le singole ore
  come osservazioni indipendenti; considerare autocorrelazione e cluster.
- Stimare la potenza mediante simulazione del disegno effettivo, oppure
  usare formule coerenti con frequenza, varianza e pairing.
- Applicare intervalli e test appaiati appropriati; usare bootstrap a
  blocchi per serie dipendenti ove giustificato. Correggere molteplicità
  con una famiglia definita (es. Holm). Separare analisi esplorative.
- Pubblicare risultati per scenario/seed, effect size e incertezza.
- Distinguere percentuale di scenari vinti, percentuale di rendimenti
  positivi e frequenza di vittoria dei singoli run.

Accettazione: ogni claim inferenziale ha un test o intervallo associato,
con assunzioni esplicite; nessuna pseudoreplicazione delle ore simulate.

=======================================================================
M5 [P0] — CORREZIONE DEL 28,47% NON PROPAGATA
Riferimenti: p. 16 §6.3–6.5; pp. 17–19 eq. (28–34); conclusioni.

Problema: il 28,47% è dichiarato erroneo a p. 16, ma riutilizzato per
capacity, alpha decay e break-even. Il 2,03% è inoltre descritto sia
come rendimento su 30 giorni sia come media su scenari di 7/30/90 giorni.
Non si può annualizzare la media di orizzonti differenti come se fosse
un rendimento a 30 giorni. Rendimento lordo e alpha non sono sinonimi.

Azioni:
- Ricostruire rendimenti per orizzonte dai dati grezzi, chiarendo pesi,
  aggregazione, benchmark e definizione di alpha.
- Separare rendimento semplice annualizzato e composto; non presentare
  estrapolazioni sintetiche come previsioni reali.
- Rigenerare costi, capacity e break-even solo con input giustificati.
- Eq. (33): per fee fissa f_m e performance fee f_p su alpha a, il
  modello semplificato è AUM_min=OpEx_annuo/(f_m+f_p*a), non il prodotto
  management fee*net alpha. Esplicitare limiti, hurdle e high-water mark
  se pertinenti; non trattare stime illustrative come misure empiriche.
- Introdurre un registro machine-readable delle metriche e generare
  tabelle, figure, abstract e conclusioni dalla stessa fonte.

Accettazione: nessun valore obsoleto nei claim; audit automatico delle
unità e dei riferimenti numerici; ogni stima derivata tracciabile.

=======================================================================
M6 [P1] — GARANZIE TEORICHE NON SUFFICIENTEMENTE GIUSTIFICATE
Riferimenti: pp. 8–10, eq. (9–11); pp. 25–27, eq. (45–60).

Problema: il bound uniforme O(h^(-1/2)) sull'intera classe di funzioni
sequence-to-prediction non segue dalla sola definizione della classe.
I bound di generalizzazione e le garanzie di convergenza di Adam,
REINFORCE e actor-critic richiedono ipotesi più precise. Il discount
factor garantisce convergenza della somma con reward adeguatamente
controllati, non la convergenza dell'algoritmo di ottimizzazione.

Azioni:
- Definire dominio, misura L2, classe target, regolarità, norma dei pesi,
  boundedness della loss e dipendenza temporale dei campioni.
- Verificare ogni teorema con fonte primaria e ipotesi complete; se non
  applicabile, rimuovere il bound o presentarlo come ipotesi da studiare.
- Distinguere Adam da varianti con garanzie specifiche; esplicitare step
  size, condizioni stocastiche, smoothness e tipo di convergenza.
- Per REINFORCE/actor-critic, verificare unbiasedness, varianza, stabilità,
  mixing e separazione delle timescale; non promettere convergenza globale.
- Allineare POMDP/PO-SMDP e MDP, durate delle opzioni, fattori di sconto
  e Bellman equations; distinguere V^pi da V* quando compare un max.

Accettazione: registro claim-teorema-ipotesi-fonte; nessuna garanzia
non dimostrata o trasferita da un setting incompatibile.

=======================================================================
ULTERIORI CONTROLLI E RACCOMANDAZIONI [P1/P2]

A. Novità e related work (pp. 2–4, 35–37): confrontare esplicitamente
con HRL per allocazione/esecuzione, non rivendicare la novità della sola
separazione gerarchica. Verificare tutte le citazioni, titoli, autori,
identificativi e claim di priorità. Non ho verificato la bibliografia.

B. Leakage e dati reali (pp. 12–13, 31–32): preservare event-time alignment,
as-of joins, survivorship bias, feature lineage e data lag. Dimostrare
che sono implementati, non solo descritti. Aggiungere walk-forward
out-of-sample, più asset, regimi reali, costi e slippage realistici;
congelare il test finale e non usarlo per tuning. Se si resta su dati
sintetici, limitare esplicitamente la portata dei risultati.

C. Coerenza rischio/portafoglio (pp. 9–11, 27, 37–39): controllare
convenzione CVaR su loss vs return e livello 0.05 vs 0.95; per la CVaR
empirica usare la formulazione Rockafellar–Uryasev anche in presenza di
atomi e pareggi. Con il quantile empirico definito in A.1, il VaR 95%
dell'esempio a dieci osservazioni è 3%, non 2,5%; il tail set strettamente
superiore risulta vuoto. Controllare budget long-short e cash: con pesi
netti e cash firmato, sum(w)+c=1; gross exposure separata. Uniformare
vincoli long-only vs leverage e convertire variazioni di peso in quantità
monetarie o unità negoziate prima di confrontarle con ADV.

D. Complessità (pp. 21–23): verificare eq. (36–39). Per una LSTM standard
single-layer il forward è O(T*h*(d+h)) a batch unitario; includere batch,
layer, numero di esempi e costo dell'attention separatamente. Distinguere
stime teoriche da misure di latenza effettive; misurare hardware, batch,
precisione e percentili di latenza. Non imporre requisiti HFT a un agente
strategico daily/weekly senza giustificazione.

E. Coerenza delle metriche (pp. 24, 28–29, 39): verificare 17.424 punti
rispetto a 4*(7+30+90)*24=12.192 punti nominali per un run per scenario;
chiarire warm-up, run e aggregazione. Distinguere Sharpe 0,82 da media
Sharpe 1,67, specificando frequenza e annualizzazione. Eq. (77):
(100,125-100)/100=0,00125=0,125%=12,5 bps, non 0,125 in unità decimali.
Verificare VWAP, slippage, costi e unità con test numerici.

F. Editing globale (intero PDF): renderizzare Mermaid e tabelle invece
di lasciare markup grezzo; correggere numerazione delle sezioni e residui
L3/EMA della vecchia architettura; uniformare notazione, riferimenti,
terminologia e unità. Ridurre superlativi non supportati (es. first,
unprecedented). Distinguere misure, stime illustrative e ipotesi.

G. Riproducibilità: fornire URL/commit immutabile del repository,
manifest dei dati, seed, dipendenze, configurazioni, log, output grezzi,
script di analisi e comando end-to-end. Verificare la riproduzione in
ambiente pulito. Dichiarare uso dell'AI e responsabilità dell'autore.

=======================================================================
PIANO OPERATIVO E RELEASE GATES

1. Archiviare v1, codice e risultati originali; creare branch v2 e issue
   per ciascun punto. Non sovrascrivere gli artefatti storici.
2. Correggere matematica, simulatore e unità; introdurre test di regressione.
3. Congelare protocollo sperimentale, split, comparatori e analisi prima
   di osservare nuovi outcome; registrare gli amendment con data e motivo.
4. Eseguire baseline, HRL, ablation e validazione out-of-sample. Conservare
   anche run falliti, criteri di esclusione e risultati negativi.
5. Rigenerare tutte le metriche e il manoscritto; eseguire audit di
   consistenza semantica globale indipendente dagli autori delle modifiche.
6. Revisione avversariale matematica, statistica, bibliografica ed empirica;
   risolvere ogni P0 o ritirare il claim. Registrare P1/P2 residui e motivi.
7. Rieseguire gli artefatti in ambiente pulito; revisione umana finale.
8. Pubblicare v2 con changelog esplicito, correzioni v1 e nuovi risultati.

DEFINITION OF DONE
- Nessun P0 aperto che comprometta i claim mantenuti.
- Ogni numero e figura riconducibile a un artefatto verificabile.
- Ogni risultato matematico accompagnato da ipotesi e derivazione/fonti.
- Nessuna equivalenza, superiorità o significatività dedotta da assenza
  di evidenza; nessuna promozione retroattiva di endpoint esplorativi.
- Risultati negativi conservati; conclusioni proporzionate alle evidenze.
- Approvazione umana del manoscritto e del registro delle correzioni.

Nota finale: questo piano consolida tutti i rilievi della review precedente
e aggiunge alcuni controlli algebrici e di coerenza puntuali. Non equivale
a una replica indipendente o a una verifica esaustiva del repository.
```
