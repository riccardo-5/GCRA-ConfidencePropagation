# Risultati sperimentali e discussione

Bozza di capitolo in italiano, coerente con la [metodologia congelata](metodologia.md).
I risultati derivano esclusivamente dai report originali archiviati durante
le fasi A–C; nessuna nuova esecuzione, modifica della pipeline o scelta di
iperparametri. Le tabelle sono ricavate dai CSV finali e di ablation e dal
report JSON della fase C. Tutti i valori mIoU, accuracy, ECE e coverage sono
espressi in percentuale; pp indica differenza in punti percentuali, non una
variazione percentuale relativa. I valori sono arrotondati soltanto per
la presentazione; i delta sono calcolati prima dell'arrotondamento.

## 1. Protocollo e obiettivi

L'analisi sperimentale mira a distinguere tre aspetti: l'effetto della
test-time augmentation e della selezione dei target, il contributo
semantico e di calibrazione delle varianti di fusione, e l'impatto
dell'utilizzo di pose stimate al posto delle pose ufficiali KITTI.
La valutazione considera le prime 200 scansioni di ciascuna sequenza
08, 09 e 10, per un totale di 600 scansioni distinte. Si utilizza un
modello MinkUNet18 congelato a sette macroclassi, senza aggiornamenti
dei pesi durante gli esperimenti. Sono ignorate le label non valutabili.

| Sequenza | Punti globali | Punti trasferiti KISS-ICP | Quota trasferita (%) |
|---|---:|---:|---:|
| 08 | 23.358.158 | 1.234.717 | 5,29 |
| 09 | 24.876.343 | 1.574.503 | 6,33 |
| 10 | 24.077.046 | 1.036.037 | 4,30 |

Il supporto complessivo è pari a 72.311.547 osservazioni di punti validi
(non punti fisici unici nello spazio) e 3.845.257 osservazioni trasferite
con KISS-ICP. Le regioni `all`, `far` e `transferred` si
sovrappongono: non se ne sommano i conteggi. La mappa dei sette gruppi
semantici del progetto differisce da quella ufficiale di SemanticKITTI
e da quella upstream GIPSO, perciò non si confrontano questi numeri
direttamente con le rispettive leaderboard. La sequenza 08 ha guidato
le ablation, 10 ha informato la scelta del metodo, mentre 09 è stata
valutata in seguito al congelamento della configurazione. Il termine
"indipendente" descrive l'ordine degli esperimenti, non certifica
l'assenza di sovrapposizioni con il training storico del checkpoint.

## 2. Ablation preliminari: TTA e selezione del target

Sulla sequenza 08 la rete Source a vista singola ottiene una mIoU del
41,004% e un ECE globale del 27,781%. L'aggregazione aritmetica di quattro
viste (TTA) riduce l'ECE globale al 19,001%, ma anche la mIoU al 40,359%;
l'accuracy globale passa dal 60,208% al 58,856%. Questa aggregazione appare
quindi più calibrata secondo l'ECE utilizzato, ma meno accurata.
Le singole viste trasformate hanno mIoU del 38,511%, 36,471% e 35,323%,
inferiori alla vista identità. Il dato non implica che la TTA sia
intrinsecamente inefficace: riguarda le trasformazioni, il modello e
l'aggregazione qui valutati.

Con selezione OR e fusione fissa, la propagazione single-view con KISS-ICP
porta la mIoU al 42,247%, contro 41,549% con KITTI. Con quattro viste
le rispettive varianti ottengono 40,701% e 40,700%. Il vantaggio di
KISS-ICP rispetto a KITTI si riduce da circa 0,698 pp a 0,0005 pp.
Questo suggerisce che, in questo protocollo, l'aggregazione multivista
attenui l'effetto osservato della geometria, senza identificare una
causa univoca né dimostrare un'interazione causale generalizzabile.

La seconda ablation distingue i criteri di eleggibilità del target.
La tabella riporta mIoU globale (%) sulla sola sequenza 08, con i
nomi di gate dei report originali.

| Gate | KITTI (1 vista) | KISS-ICP (1 vista) | SuMa (1 vista) | KISS-ICP (4 viste) |
|---|---:|---:|---:|---:|
| or | 41,549 | 42,247 | 42,226 | 40,701 |
| distance | 40,991 | 41,003 | 41,003 | 40,356 |
| confidence | 41,565 | 42,258 | 42,235 | 40,701 |
| and | 41,006 | 41,014 | 41,013 | 40,357 |
| agree | 41,078 | 41,127 | 41,122 | 40,297 |
| disagree | 41,476 | 42,127 | 42,111 | 40,766 |

Il gate basato sulla distanza ha risultati molto vicini alla Source,
mentre quello basato sulla confidenza riproduce o supera di poco
l'OR per tutti e tre i backend single-view. L'AND è restrittivo e
produce risultati vicini alla rete di partenza. Il disaccordo fra
viste è più utile dell'accordo nel protocollo osservato; tuttavia
non supera il gate confidence nella configurazione single-view
KISS-ICP, e richiede le inferenze multivista. Con quattro viste il
gate disagree KISS-ICP è leggermente migliore del confidence
(40,766% contro 40,701%), ma non supera la Source single-view.
Per semplicità e in base all'evidenza della 08, si mantiene una
sola vista e il gate confidence come protocollo finale. Non si
implementano nuove loss, prototipi, EMA o meccanismi di adattamento
online: non sono necessari per rispondere alla domanda sperimentale.

## 3. Risultati finali della fusione

### 3.1. Prestazioni globali

Le varianti Source, Fixed, Ratio e Geometry condividono la stessa
rete e le stesse predizioni iniziali; le tre fusioni usano le
medesime coppie e corrispondenze per un backend. Source è riportata
una sola volta perché indipendente dalle pose. La tabella riassume
il protocollo finale KISS-ICP sulle tre sequenze.

| Sequenza | Source mIoU | Fixed mIoU | Ratio mIoU | Geometry mIoU | Geometry − Source (pp) | Geometry − Fixed (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 08 | 41,004 | 42,258 | 42,254 | 42,049 | +1,044 | −0,209 |
| 09 | 38,088 | 39,146 | 39,159 | 39,014 | +0,926 | −0,132 |
| 10 | 29,983 | 29,994 | 29,992 | 30,137 | +0,154 | +0,144 |

Fixed migliora la mIoU globale rispetto a Source sulle tre sequenze,
ma sulla 10 il guadagno è appena +0,010 pp (e l'accuracy globale è
lievemente inferiore a Source). Geometry migliora la mIoU rispetto
a Source in ciascun campione: +1,044 pp, +0,926 pp e +0,154 pp.
Rispetto a Fixed, perde 0,209 pp sulla 08 e 0,132 pp sulla 09,
ma guadagna 0,144 pp sulla 10. Ratio è molto vicina a Fixed nella
mIoU globale. I risultati non autorizzano a concludere che Geometry
sia universalmente superiore; l'obiettivo della modulazione è il
compromesso tra prestazioni semantiche e affidabilità.

L'ECE globale Geometry è 27,138%, 11,727% e 32,119%, sistematicamente
minore di Fixed (27,493%, 11,786%, 33,083%). Tuttavia sulla 10 rimane
leggermente sopra Source (32,034%). La regione trasferita rappresenta
solo il 4,30–6,33% dei punti validi: le metriche globali possono
mascherare variazioni locali anche significative in ampiezza.

Nella regione `far` (raggio oltre 25 m) le variazioni di mIoU
Geometry vs Source sono soltanto +0,090, +0,037 e −0,019 pp nelle
tre sequenze; la propagazione finale usa infatti il gate confidence,
non un requisito di distanza del target. Non sosteniamo quindi
che sia stato dimostrato un miglioramento consistente della
segmentazione a lunga distanza in senso stretto.

Grafico: [delta mIoU](../figures/delta_miou.pdf).
Tabella LaTeX con ECE globale: [fusion_comparison.tex](../tables/fusion_comparison.tex).

### 3.2. Affidabilità sui punti trasferiti

Per isolare l'effetto della fusione, si esaminano i punti validi
nella stessa maschera trasferita KISS-ICP. In questa regione,
Fixed può aumentare la confidenza anche quando il trasferimento
semantico non è corretto. La tabella confronta l'ECE (15 bin).

| Sequenza | Source ECE | Fixed ECE | Ratio ECE | Geometry ECE | Riduzione relativa vs Fixed |
|---|---:|---:|---:|---:|---:|
| 08 | 12,810 | 22,487 | 7,075 | 3,477 | 84,54% |
| 09 | 11,669 | 23,853 | 8,796 | 5,128 | 78,50% |
| 10 | 13,967 | 38,239 | 22,516 | 15,910 | 58,39% |

Il passaggio Fixed → Ratio riduce già l'ECE in tutti e tre i
campioni; Geometry introduce un'ulteriore riduzione assoluta di
3,598, 3,667 e 6,606 pp rispetto a Ratio. Il fattore geometrico
è quindi associato a un miglioramento ulteriore della calibrazione
locale rispetto al solo rapporto di confidenze, nel confronto
controllato a maschera fissa. Il beneficio relativo rispetto a
Fixed è 84,54%, 78,50% e 58,39%. Queste percentuali sono
riduzioni relative, non punti percentuali.

Sulla 10 Geometry conserva però un ECE locale superiore a
Source di 1,943 pp. Il riferimento Source è importante: un
metodo può mitigare l'overconfidence introdotta da Fixed senza
migliorare la calibrazione rispetto alla predizione originale.

Grafico: [ECE sui punti trasferiti](../figures/transferred_ece.pdf).

### 3.3. Relazione fra accuracy, confidenza e selezione delle pseudo-label

| Seq. | Variante | Accuracy (%) | Confidenza media (%) | Coverage (%) | Pseudo-label accuracy (%) |
|---|---|---:|---:|---:|---:|
| 08 | Source | 42,31 | 55,12 | 36,76 | 46,86 |
| 08 | Fixed | 57,64 | 80,13 | 98,45 | 57,89 |
| 08 | Ratio | 57,63 | 62,85 | 58,07 | 62,10 |
| 08 | Geometry | 55,03 | 57,96 | 45,06 | 63,83 |
| 09 | Source | 44,41 | 56,08 | 38,48 | 49,49 |
| 09 | Fixed | 56,11 | 79,96 | 95,80 | 56,90 |
| 09 | Ratio | 56,12 | 64,70 | 65,60 | 65,30 |
| 09 | Geometry | 55,02 | 60,08 | 51,75 | 65,93 |
| 10 | Source | 41,79 | 55,76 | 37,47 | 44,43 |
| 10 | Fixed | 41,55 | 79,79 | 95,80 | 41,78 |
| 10 | Ratio | 41,55 | 64,07 | 63,51 | 47,72 |
| 10 | Geometry | 43,79 | 59,70 | 50,35 | 49,90 |

La fusione fissa porta la confidenza media dei punti trasferiti
verso l'80% in tutte le sequenze, mentre l'accuracy varia fra
41,55% e 57,64%. Si osserva dunque una forte sovrastima media
della correttezza, particolarmente sulla 10. Geometry riduce
la confidenza media verso il 58–60%. Sulla 08 e sulla 09
l'accuracy locale è inferiore a Fixed (di 2,62 e 1,08 pp),
mentre sulla 10 è superiore di 2,24 pp. In tutte le sequenze
è superiore a Source. La mIoU locale di Geometry è superiore
a Fixed e Ratio nei tre campioni, ma mIoU e accuracy misurano
aspetti differenti della distribuzione degli errori per classe.

Rispetto a Source, Geometry produce saldi netti di 157.008,
167.090 e 20.694 osservazioni correttamente classificate in
più sui medesimi punti trasferiti. Non si tratta di conteggi di
sole correzioni: alcuni punti corretti in partenza vengono
danneggiati. I saldi sono ricavati da supporto × differenza
di accuracy e arrotondati all'intero. Il contributo netto alla
accuracy globale coincide, entro precisione numerica, con il
saldo nella regione trasferita.

Alla soglia di accettazione 0,60 Geometry aumenta la precisione
delle pseudo-label accettate rispetto a Fixed, ma riduce la
coverage locale dal 98,45% al 45,06% sulla 08, dal 95,80% al
51,75% sulla 09 e dal 95,80% al 50,35% sulla 10. Questa è una
forma di selettività, non una dimostrazione di superiorità a
coverage equivalente. Per sostenerla servirebbero curve
rischio–coverage o più soglie misurate; i dati archiviati
non consentono di ricostruire tali curve. Inoltre l'ECE è
calcolato su tutti i punti della maschera (non solo gli
accettati): la maggiore precisione del sottoinsieme selezionato
non spiega da sola il calo di ECE.

Grafico: [precisione/coverage alla soglia fissa](../figures/precision_coverage.pdf).
Tabella LaTeX: [transferred_comparison.tex](../tables/transferred_comparison.tex).

## 4. Confronto delle pose KITTI e KISS-ICP

La stima di pose tramite KISS-ICP è stata valutata come possibile
alternativa per l'allineamento geometrico. La scelta delle coppie
temporali rimane ancorata alle pose KITTI: cambiando il backend
si confronta l'effetto della trasformazione relativa, senza
dimostrare un sistema completamente indipendente da KITTI.

| Seq. | Variante | KITTI mIoU (%) | KISS-ICP mIoU (%) | KISS − KITTI (pp) |
|---|---|---:|---:|---:|
| 09 | Fixed | 39,149 | 39,146 | −0,003 |
| 09 | Ratio | 39,163 | 39,159 | −0,005 |
| 09 | Geometry | 38,963 | 39,014 | +0,051 |
| 10 | Fixed | 29,986 | 29,994 | +0,008 |
| 10 | Ratio | 29,986 | 29,992 | +0,006 |
| 10 | Geometry | 30,131 | 30,137 | +0,007 |

Il massimo scostamento assoluto della mIoU globale in questa
comparazione è circa 0,051 pp. Le differenze possono cambiare segno
fra sequenze e varianti. Sulla maschera comune della 09
(1.509.589 punti), Geometry ottiene mIoU 21,015% con KISS-ICP e
21,337% con KITTI; sulla 10 (1.012.314 punti) rispettivamente
17,555% e 17,556%. Questi risultati confermano la fattibilità del
backend alternativo, ma non una superiorità sistematica.
Il confronto sulla maschera comune controlla il supporto,
non impone che la corrispondenza specifica sia identica.

Il contributo della tesi va quindi identificato nella modulazione
della fusione, non nell'odometria. KISS-ICP resta un confronto
strumentale utile e riproducibile, non una condizione necessaria
del metodo proposto. Vedi [pose_comparison.tex](../tables/pose_comparison.tex)
e i CSV completi per le altre metriche.

## 5. Risultati qualitativi

Le figure illustrano i quattro frame estremi in base al saldo
netto Geometry − Fixed sui punti trasferiti validi. Sono stati
selezionati intenzionalmente un massimo e un minimo per ciascuna
sequenza, non campioni rappresentativi.

| Seq./frame | Source (%) | Fixed (%) | Geometry (%) | Saldo Geometry − Source | Saldo Geometry − Fixed |
|---|---:|---:|---:|---:|---:|
| 09/133 | 42,0 | 40,4 | 44,2 | +349 | +610 |
| 09/174 | 38,2 | 65,5 | 55,2 | +1784 | −1085 |
| 10/176 | 43,1 | 30,6 | 38,4 | −439 | +718 |
| 10/060 | 42,3 | 62,2 | 55,3 | +1011 | −540 |

Nel frame 09/133 si osservano correzioni localizzate in prossimità
della diramazione stradale e dei margini semantici. Nel frame
10/176 l'attenuazione migliora Fixed ma non ripristina la
prestazione di Source: è un esempio di trasferimento negativo.
I frame 09/174 e 10/060 mostrano il caso opposto, dove Geometry
migliora Source ma rinuncia a una parte delle correzioni utili
ottenute da Fixed. Sulla 10/060 permane anche una regione di
disaccordo terrain/vegetation. Non si può attribuire con
certezza il fenomeno a moto degli oggetti, drift, errore verticale
o specifiche corrispondenze dai soli pannelli top-down.

Gli otto saldi sono stati riconciliati con il JSON e i PNG ricevuti
dall'autore. Si propongono 09/133 e 10/176 nel capitolo e gli altri
due frame in appendice. Le immagini restano su Drive; le
didascalie, i conteggi e le limitazioni dell'impaginazione sono
nella [revisione qualitativa](revisione_qualitativa.md).
I pannelli non misurano direttamente l'ECE, che deve essere
discusso con le tabelle quantitative.

## 6. Costo computazionale e riproducibilità

I tempi mediani (ms) sono misurati su Tesla T4, con sei coppie
attive distinte per sequenza, due ripetizioni per coppia dopo
warm-up, sincronizzazione CUDA e alternanza dell'ordine dei metodi.

| Seq. | Inferenza corrente | Inferenza passata | Fixed totale | Geometry totale | Fixed fusione | Geometry fusione |
|---|---:|---:|---:|---:|---:|---:|
| 09 | 249,54 | 255,56 | 391,01 | 391,32 | 0,214 | 0,436 |
| 10 | 226,72 | 238,10 | 338,48 | 338,56 | 0,216 | 0,469 |

Il costo aggiuntivo della sola fusione è circa 0,222 ms e
0,253 ms (differenze fra mediane). I tempi mediani appaiati
Geometry − Fixed sull'intera propagazione sono +0,082 ms sulla
09 e +0,115 ms sulla 10; gli intervalli interquartili
[−0,297; +0,357] e [−0,954; +0,928] ms attraversano lo zero.
Sulla 10 la differenza media appaiata è +9,435 ms, evidenziando
variabilità che non può essere diagnosticata dal solo aggregato.
Non si sostiene equivalenza statistica dei tempi. Il rapporto
tra la mediana della ricerca kNN e quella della propagazione
Geometry è circa 99% in entrambi i campioni: la ricerca dei
vicini, non la modulazione di alpha, è la componente dominante
nel benchmark.

La stima mediana di una coppia fredda (due inferenze + propagazione)
è 913,89 ms sulla 09 e 800,27 ms sulla 10 per Geometry. Non
include I/O, odometria o visualizzazione; l'inferenza precedente
potrebbe essere riutilizzata. Non costituisce una misura della
latenza end-to-end o un risultato real-time.

KISS-ICP 1.2.3 è stato valutato separatamente su CPU con un thread,
200 scansioni della 09 e deskew disabilitato. Il tempo mediano
è 141,73 ms, il medio 145,39 ms; la traiettoria riprodotta coincide
esattamente con quella in cache. Il costo CPU non va sommato
meccanicamente ai tempi GPU senza misurare la pipeline integrata.
La riproduzione dimostra la coerenza di quella configurazione,
non l'accuratezza assoluta dell'odometria.

Il controllo di fase C ha verificato l'identità interna dei
checkpoint dei sei manifest e riprodotto 120 vettori di conteggio
campionati, con deviazione massima dei bin interi pari a zero.
Ciò corrobora la riproducibilità, non una ripetizione integrale
delle 600 scansioni o identità bitwise dei logits.
Vedi [report fase C](../phase_c/results/README.md).

## 7. Discussione e limiti

Il risultato principale è la riduzione dell'errore di calibrazione
introdotto dalla propagazione a peso fisso, grazie a una
modulazione deterministica e localmente geometrica. La
predizione semantica globale non è sempre migliore di Fixed,
ma Geometry conserva un vantaggio rispetto alla Source sui
tre campioni e riduce l'ECE locale rispetto a Fixed e Ratio.
L'ulteriore penalizzazione gaussiana è semplice da calcolare
e non richiede addestramento. Questi risultati motivano
l'adozione del peso adattivo quando la qualità delle confidenze
è prioritaria, non una garanzia di superiorità per qualunque
obiettivo o sequenza.

I principali limiti sono:

- Campioni di sole 200 scansioni per sequenza; 08 e 10 hanno
  contribuito alla scelta del metodo. Non sono disponibili
  intervalli di confidenza a livello di sequenza.
- Mappatura a sette macroclassi specifica del progetto; non
  confrontabilità diretta con benchmark ufficiali/upstream.
- Identità binaria con il rilascio originale del checkpoint e
  split storico di training non certificati. La coerenza
  interna dei pesi non esclude sovrapposizioni storiche.
- ECE top-label a 15 bin non descrive tutta la calibrazione;
  coverage diversa rende condizionale la precisione delle
  pseudo-label. Non sono disponibili curve a parità di coverage.
- Il gate finale non garantisce target distanti. Il pairing
  resta dipendente da KITTI e la geometria non risolve il moto
  indipendente di oggetti o le occlusioni.
- Confronti qualitativi selezionati agli estremi e timing
  campionati; non ci sono prove di equivalenza statistica
  o di prestazioni real-time.
- Nessun aggiornamento dei pesi, né esperimenti di retraining
  sulle pseudo-label. Non si può concludere che le pseudo-label
  migliorerebbero un successivo adattamento del modello.

Per una tesi di bachelor, l'estensione più naturale da discutere
come lavoro futuro, anziché aggiungere complessità alla pipeline
attuale, è una validazione su sequenze più lunghe, con pairing
interamente derivato da KISS-ICP e confronto calibration/coverage
a soglie equivalenti.

## 8. Sintesi

È stata realizzata una pipeline funzionante di trasferimento
temporale delle distribuzioni semantiche, con rete congelata.
La fusione adattiva migliora soprattutto la calibrazione locale
rispetto alla fusione fissa, mantenendo variazioni della mIoU
globale contenute (e migliori rispetto a Source nei campioni
considerati). KISS-ICP è un possibile backend di allineamento,
non il contributo centrale. I risultati supportano il metodo
come proposta empirica di trasferimento più conservativo, con
costi aggiuntivi modesti nel benchmark, e indicano chiaramente
i casi in cui il trasferimento può essere dannoso.

## Materiale riproducibile

- [Indice report](../report_index.csv), [metriche finali](../metrics.csv),
  [ablation](../ablation_metrics.csv), [verifica fase A](../verification.json).
- [Provenienza e riferimenti](../provenance/README.md),
  [bibliografia](../provenance/references.bib).
- [Fase C JSON](../phase_c/results/summary.json),
  [tempi aggregati](../phase_c/results/timing_summary.csv).
- [Revisione e didascalie](revisione_qualitativa.md).
