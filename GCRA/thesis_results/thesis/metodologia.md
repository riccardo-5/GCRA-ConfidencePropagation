# Metodologia — propagazione temporale con fusione adattiva geometrica

Bozza di capitolo per la tesi (italiano). Codice di riferimento congelato:
[0e92c85](https://github.com/riccardo-5/GCRA-ConfidencePropagation/tree/0e92c857b15e5ee8388f66c8b40b819b352223ce).
Per gli esperimenti storici si mantengono i commit indicati nell'[indice dei report](../report_index.csv).
La presente bozza descrive la pipeline effettivamente valutata, non modifica il codice
e non attribuisce alla rete capacità di apprendimento non dimostrate.

## 1. Obiettivo e collocazione del metodo

La segmentazione semantica di nuvole di punti LiDAR in scenari di guida è
condizionata dalla distanza dal sensore, dalla densità del campionamento e
dalla variazione delle condizioni di acquisizione. Il problema affrontato
in questo lavoro è migliorare l'affidabilità delle predizioni di una rete
preaddestrata mediante informazioni disponibili in scansioni precedenti.
Un punto osservato in passato a distanza ridotta dal sensore può offrire
una distribuzione semantica utile quando una regione corrispondente è
osservata successivamente con maggiore incertezza.

Il lavoro parte dall'infrastruttura GCRA del progetto, ma isola il problema
della propagazione temporale delle probabilità a rete congelata. Diversamente
da un adattamento online dei parametri, il metodo proposto interviene
esclusivamente nello spazio delle predizioni: non richiede retropropagazione,
ottimizzazione, aggiornamento della BatchNorm o addestramento sul target.
La test-time augmentation (TTA) multi-vista è studiata come ablation.
Nel resto del capitolo, TTA indica test-time augmentation, non test-time
adaptation mediante aggiornamento dei pesi.

Il contributo specifico consiste nello sostituire il coefficiente costante
della fusione temporale con un coefficiente dipendente dalla confidenza delle
due predizioni e dalla distanza geometrica locale delle corrispondenze.
Il disegno permette di confrontare separatamente il contributo della
propagazione, quello della modulazione basata sulla confidenza e quello
del fattore geometrico. La stima delle pose tramite KISS-ICP è un confronto
secondario, non un nuovo algoritmo di odometria.

## 2. Predizione semantica di riferimento

Sia $\mathcal{P}_t=\{x_{t,i}\}_{i=1}^{N_t}$ la nuvola di punti al frame $t$,
con $x_{t,i}\in\mathbb R^3$ espresso nel sistema locale del LiDAR, in metri.
Il modello $f_\theta$ è una MinkUNet18 a convoluzioni sparse, con un canale
di ingresso (feature costante unitaria nel protocollo valutato) e $C=7$
classi in uscita. Le coordinate sono voxelizzate con risoluzione di 0,05 m.
La softmax viene applicata ai logit del voxel e le probabilità vengono
riassociate ai punti originali tramite la mappa inversa della
voxelizzazione. La predizione per il punto $i$ è

$$
p_{t,i}=\operatorname{softmax}(f_\theta(\mathcal{P}_t))_i,
\quad \hat y_{t,i}=\arg\max_c p_{t,i,c},
\quad c_{t,i}=\max_c p_{t,i,c}.
$$

La notazione include implicitamente voxelizzazione e devoxelizzazione.
La massima probabilità softmax è impiegata come score di confidenza, non
come probabilità di correttezza già calibrata. I parametri $\theta$ restano
congelati; l'inferenza è eseguita in modalità eval e senza gradienti.

La configurazione e il nome del checkpoint
`epoch=99-step=12499.ckpt` sono coerenti con il modello sorgente Synth4D-KITTI
distribuito nell'ambito di GIPSO (Saltori et al., 2022). L'identità binaria
con il rilascio upstream e l'effettivo split di addestramento non sono stati
verificati. L'audit della fase C corrobora invece l'identità dei pesi convertiti
utilizzati nei sei esperimenti del progetto. Si rimanda alla
[provenienza](../provenance/README.md) per i dettagli e la bibliografia.

### 2.1. Ablation della test-time augmentation

Nella TTA multi-vista si calcolano quattro predizioni, ciascuna riassociata
agli stessi punti originali prima dell'aggregazione. Se $p_{t,i}^{(v)}$
è la distribuzione prodotta nella vista $v$, si utilizza la media aritmetica

$$
\bar p_{t,i}=\frac{1}{4}\sum_{v=0}^{3}p_{t,i}^{(v)}.
$$

Le viste deterministiche sono: identità; riflessione X, rotazione attorno a Z
di $+\pi/6$ e scala 1,02; riflessione Y, rotazione $-\pi/6$ e scala 0,98;
riflessione X e Y, rotazione $+\pi/4$ e scala 1. Queste trasformazioni non
modificano il modello. Il disaccordo discreto è definito dalla presenza
di almeno due classi argmax distinte fra le quattro viste.

Le ablation sulla sequenza 08 valutano la TTA, la selezione del target per
distanza, confidenza, disgiunzione/congiunzione e accordo/disaccordo.
Poiché la media multi-vista non ha prodotto un vantaggio globale di mIoU
nel protocollo osservato, gli esperimenti finali usano solo la vista
identità. Questo limita la complessità e isola il contributo della
geometria: non dimostra l'inutilità generale della TTA.

## 3. Selezione temporale e allineamento nello spazio

A ogni frame corrente $t$ viene associato al più un frame passato $j<t$.
La selezione cerca all'indietro, entro 45 frame, il primo frame la cui
traslazione rispetto a $t$ sia almeno 10 m. Se non esiste, usa $j=t-15$
quando disponibile; altrimenti non esegue il trasferimento. La distanza
è calcolata dalle pose KITTI anche negli esperimenti con KISS-ICP.
Non si usa il frame corrente come proprio predecessore né si utilizzano
scansioni future.

Sia $T_t\in SE(3)$ la trasformazione dal frame LiDAR $t$ al sistema
di riferimento iniziale. Per le pose KITTI, con calibrazione $A$
dal LiDAR alla camera di riferimento e posa camera $P_t$, la conversione
usata è $T_t=A^{-1}P_t A$. Per KISS-ICP, le pose stimate vengono trattate
direttamente come trasformazioni LiDAR nel riferimento iniziale.
Si verifica la coerenza delle matrici (rotazioni ortonormali, determinante
positivo, origine iniziale) nell'ambito dei controlli sulle pose.

La proiezione di un punto passato nel sistema corrente è data da

$$
\begin{bmatrix}\tilde x_{j,k}\\1\end{bmatrix}
= T_t^{-1}T_j\begin{bmatrix}x_{j,k}\\1\end{bmatrix}.
$$

La trasformazione compensa il moto del sensore, non il moto indipendente
degli oggetti. KISS-ICP 1.2.3 viene usato come backend alternativo per la
trasformazione relativa (deskew disattivato, un thread di registrazione
nel protocollo congelato). SuMa è presente nelle ablation iniziali 08,
ma non nel confronto finale KITTI/KISS-ICP delle sequenze 09 e 10.
Il mantenimento del pairing KITTI consente il confronto controllato
dell'allineamento; non dimostra un funzionamento interamente indipendente
dalle pose ufficiali.

## 4. Propagazione temporale delle probabilità

### 4.1. Maschere di selezione

Si definisce l'insieme dei punti sorgente affidabili

$$
S_j=\{k: \|x_{j,k}\|_2<20\,\mathrm{m}\ \land\
                \max_c p_{j,k,c}>0.85\}.
$$

La distanza è misurata rispetto al sensore nel frame passato, prima
della proiezione. Nel protocollo finale il target candidato è

$$
L_t=\{i:c_{t,i}<0.70\}.
$$

La soglia di distanza di 25 m definisce la regione `far` per l'analisi,
ma non è un requisito necessario affinché un punto target riceva
il trasferimento. Per conservare ordine e chunk del precedente calcolo,
l'implementazione interroga il kNN anche per la disgiunzione di `far`
e `low`; l'effettiva maschera di fusione include solo i punti `low`
con almeno una corrispondenza valida. Non si deve descrivere tale
implementazione come filtro AND distanza/confidenza.

### 4.2. Interpolazione geometrica

Per ogni punto candidato corrente $x_{t,i}$ si ricercano fino a $K=5$
vicini fra i punti sorgente proiettati. Indicando con $d_{ik}$ la distanza
euclidea fra $x_{t,i}$ e $\tilde x_{j,k}$, si mantengono i vicini con

$$
V_i=\{k\in \operatorname{kNN}(i):d_{ik}<0.30\,\mathrm{m}\}.
$$

Il punto riceve informazioni solo se $V_i$ non è vuoto. Le distribuzioni
semantiche passate sono aggregate con pesi inversamente proporzionali
alla distanza:

$$
w_{ik}=\frac{1}{d_{ik}+10^{-6}},\qquad
\tilde w_{ik}=\frac{w_{ik}}{\sum_{\ell\in V_i}w_{i\ell}+10^{-12}},
\qquad
q_i=\sum_{k\in V_i}\tilde w_{ik}p_{j,k}.
$$

La piccola costante nel denominatore tutela la stabilità numerica;
la distribuzione è normalizzata a meno del trascurabile effetto
della stabilizzazione. I vicini non validi hanno peso nullo.
L'indice temporale, le maschere e le corrispondenze sono condivisi
da Fixed, Ratio e Geometry per lo stesso backend. La geometria
non garantisce l'identità semantica: oggetti in movimento e superfici
vicine possono generare corrispondenze errate.

## 5. Fusione adattiva: contributo proposto

Per i punti attivi la distribuzione finale assume la forma

$$
p_i^{\mathrm{out}}=(1-\alpha_i)p_{t,i}+\alpha_i q_i.
$$

Per gli altri punti $p_i^{\mathrm{out}}=p_{t,i}$.
Si confrontano le seguenti varianti:

- **Source:** predizione corrente senza trasferimento.
- **Fixed:** $\alpha_i=\alpha_{\max}=0.80$.
- **Ratio:** peso modulato dalla confidenza delle distribuzioni.
- **Geometry:** Ratio moltiplicato per un fattore geometrico gaussiano.

Definendo $c_s=\max_c q_{i,c}$ e $c_t=\max_c p_{t,i,c}$, la variante Ratio è

$$
\alpha_i^{\mathrm{ratio}}=
\alpha_{\max}\frac{c_s}{c_s+c_t+10^{-12}}.
$$

Si noti che $c_s$ è la confidenza della distribuzione interpolata $q_i$,
non la media delle confidenze individuali dei punti sorgente. Questo
consente di attenuare il trasferimento anche quando i vicini presentano
distribuzioni discordanti.

Posto $d_i^{\min}=\min_{k\in V_i}d_{ik}$, Geometry è definita da

$$
\boxed{
\alpha_i^{\mathrm{geom}}=
\alpha_{\max}\frac{c_s}{c_s+c_t+10^{-12}}
\exp\left(-\frac{(d_i^{\min})^2}{2\sigma^2}\right)
},\qquad \sigma=0.15\,\mathrm{m}.
$$

Nel codice si usa il minimo di tutte le distanze kNN dei punti attivi:
poiché esiste almeno un vicino sotto soglia e il minimo è necessariamente
valido, il valore coincide con il minimo in $V_i$.

Poiché $0\le c_s/(c_s+c_t+\epsilon)\le1$ e il fattore gaussiano appartiene
a $(0,1]$, segue $0\le\alpha_i^{\mathrm{geom}}\le
\alpha_i^{\mathrm{ratio}}\le0.80$. A confidenze fissate il peso decresce
all'aumentare del residuo; a $d_i^{\min}=\sigma$ il fattore è
$e^{-1/2}\simeq0.607$ e al limite di validità 0,30 m tende a
$e^{-2}\simeq0.135$. La fusione rimane una combinazione convessa di
distribuzioni (entro precisione numerica) e non richiede nuove
feature o aggiornamenti di rete.

Il fattore geometrico è un'euristica di affidabilità locale, non una
stima probabilistica certificata dell'incertezza della posa. Può
attenuare trasferimenti errati ma anche correzioni utili. Non
garantisce minore ECE o maggiore accuratezza in ogni frame; il beneficio
deve essere verificato sperimentalmente.

## 6. Protocollo sperimentale

Si usano le prime 200 scansioni delle sequenze 08, 09 e 10 di
SemanticKITTI, con lo stesso checkpoint, mappatura semantica e
iperparametri. La 08 ha guidato le ablation; la 10 ha informato la
scelta della fusione; la 09 è stata valutata dopo il congelamento dei
parametri. La 09 è quindi indipendente nella sequenza degli esperimenti,
non necessariamente indipendente dal training storico del checkpoint.

Si impiegano sette macroclassi (vehicle, pedestrian, road, sidewalk,
terrain, manmade, vegetation); le label ignorate sono escluse dai
denominatori. La mappa specifica del progetto assegna 17 ID semantici
raw che GIPSO ignora: i punteggi non sono confrontabili direttamente né
con quelli upstream né con il benchmark ufficiale a 19 classi. Le
sequenze 09 e 10 appartengono allo split di training ufficiale
SemanticKITTI, non al test nascosto. Le etichette sono usate per
valutazione e analisi qualitativa, non come ingresso della fusione.

| Parametro | Valore congelato |
|---|---:|
| Risoluzione voxel | 0,05 m |
| Frame step di fallback | 15 |
| Finestra di ricerca | 45 frame |
| Distanza ego-motion | 10 m |
| Raggio sorgente | 20 m |
| Confidenza sorgente | > 0,85 |
| Confidenza target | < 0,70 |
| Regione far (analisi) | > 25 m |
| Numero vicini | 5 |
| Distanza massima di validità | < 0,30 m |
| Peso massimo di fusione | 0,80 |
| Sigma | 0,15 m |
| Soglia pseudo-label | >= 0,60 |
| Viste finali | 1 |

### 6.1. Metriche di valutazione

Per ogni punto valido la predizione finale è $\hat y_i=\arg\max_c
p_{i,c}^{\mathrm{out}}$ e la confidenza $c_i=\max_c p_{i,c}^{\mathrm{out}}$.
La confusion matrix a sette classi è aggregata sui punti della regione
e della sequenza prima di calcolare le metriche. Per la classe $c$,

$$
\mathrm{IoU}_c=\frac{TP_c}{TP_c+FP_c+FN_c},
\qquad
\mathrm{mIoU}=\frac{1}{|\mathcal C^*|}\sum_{c\in\mathcal C^*}\mathrm{IoU}_c,
$$

dove $\mathcal C^*$ contiene le classi con unione non nulla.
L'accuracy è il numero di predizioni corrette diviso per il numero di
punti validi. L'Expected Calibration Error (ECE) top-label, con 15 bin
uniformi di confidenza, è definito come

$$
\mathrm{ECE}=\sum_{b:|B_b|>0}\frac{|B_b|}{N}
\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|,
$$

dove $\mathrm{acc}(B_b)$ è la frazione corretta e $\mathrm{conf}(B_b)$
è la confidenza media nel bin. L'ultimo bin include confidenza 1.
ECE inferiore indica un divario medio minore tra confidenza e
accuratezza per questa discretizzazione; non garantisce da solo
precisione o calibration class-wise migliori.

Con $\tau=0.60$, si definisce la coverage come frazione dei punti
con $c_i\ge\tau$ e pseudo-label accuracy come frazione corretta fra
i punti accettati. In assenza di punti accettati quest'ultima è
indefinita. Il confronto a soglia fissa non implica parità di coverage.
Le regioni sono: `all` (tutti i punti validi), `far` (oltre 25 m),
`transferred` (maschera attiva) e, nel confronto pose, `common`
(intersezione delle maschere attive KITTI/KISS-ICP). La maschera
`transferred` è uguale fra le varianti di fusione a backend fisso,
non è necessariamente uguale fra backend diversi. Le regioni
si sovrappongono e non vanno sommate.

### 6.2. Riproducibilità e costi

Gli esperimenti sono eseguiti in Colab su Tesla T4, con Python 3.10,
PyTorch 1.13.1+cu117, CUDA 11.7 e MinkowskiEngine 0.5.4. Il workflow
archivia manifest con digest degli input e checkpoint, parametri e
commit, e pubblica su GitHub esclusivamente report aggregati; i dati
per punto e le immagini restano su Drive. I risultati storici e le
ablation sono conservati separatamente. La verifica della fase C
confronta 120 vettori di conteggio campionati con le esecuzioni
archiviate; non equivale a una ripetizione integrale di tutti gli
esperimenti o a una verifica bitwise dei logits.

Il benchmark cronometrico usa sei coppie attive deterministiche per
ognuna delle sequenze 09/10, due ripetizioni dopo warm-up, con ordine
di Fixed/Geometry alternato e sincronizzazione CUDA. Si misurano
inferenza corrente/passata, kNN, sola fusione e propagazione totale.
Il costo a coppia fredda è la somma delle due inferenze e della
propagazione, senza I/O, odometria o visualizzazione; l'inferenza
passata può essere riutilizzata. La latenza odometrica KISS-ICP è
misurata separatamente su CPU per 200 scansioni della 09. I tempi
non costituiscono una misura end-to-end di throughput real-time.

## 7. Analisi qualitativa e limiti

Per ciascuna delle sequenze 09 e 10 sono selezionati due frame attivi:
quello con massimo e quello con minimo saldo netto di predizioni
corrette aggiuntive di Geometry rispetto a Fixed, valutato sugli
stessi punti trasferiti validi. Il criterio rende espliciti sia
casi favorevoli sia sfavorevoli, ma non rappresenta una selezione
casuale o rappresentativa. I pannelli mostrano ground truth,
Source, Fixed, Geometry e le mappe di correzioni/danni rispetto a
Source e Fixed (vista dall'alto, limiti ±60 m). Le metriche si
riferiscono a tutti i punti validi, non solo alla finestra visibile.

La [revisione qualitativa dei quattro PNG](revisione_qualitativa.md)
conferma i saldi pubblicati e individua modifiche concentrate localmente,
anche ai bordi delle regioni semantiche. Nel frame 10/176 Geometry
migliora Fixed ma peggiora Source; nei frame 09/174 e 10/060 il confronto
ha segno opposto. Le proiezioni dall'alto non permettono di attribuire
gli errori con certezza a uno specifico meccanismo geometrico o dinamico.
I limiti principali sono la copertura
parziale delle sequenze, l'assenza di verifica dello split storico
del checkpoint, l'errore residuo delle corrispondenze, il pairing
ancorato a KITTI e la mancanza di intervalli di incertezza/statistical
significance per le metriche aggregate. Il metodo è una proposta
semplice per la calibrazione e propagazione delle predizioni:
non una dimostrazione di superiorità universale.

## Riferimenti e implementazione

- [Bibliografia BibTeX verificata](../provenance/references.bib): KITTI,
  SemanticKITTI, GIPSO, MinkowskiEngine, KISS-ICP, SuMa, calibration,
  test-time augmentation. Il manoscritto GCRA originale richiede ancora
  identificazione bibliografica esatta tramite PDF/DOI.
- [Configurazione](../../configs/adaptation/temporal_tta_synth4d2kitti.yaml),
  [selezione temporale e pose](../../utils/datasets/kitti_paired.py),
  [TTA wrapper](../../utils/tta_wrapper.py),
  [fusioni finali](../../scripts/fusion08.py), [kNN](../../utils/confidence_transfer.py),
  [metriche](../../scripts/metrics08.py), [script benchmark](../../scripts/gpu08.py).
- [Risultati consolidati](../README.md), [fase C](../phase_c/results/README.md).
