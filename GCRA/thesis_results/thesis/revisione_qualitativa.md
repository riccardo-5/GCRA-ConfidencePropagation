# Revisione qualitativa — fase C

Revisione completata il 30 dicembre 2026 sui quattro PNG forniti dall'autore
in `GCRA_qualitative.zip`, dimensioni 2600 × 1800 pixel ciascuno, generati dal
run [757b5b6](https://github.com/riccardo-5/GCRA-ConfidencePropagation/commit/757b5b6df1b5a56d09bf1a9d07a02d142b509994).
Fonte numerica indipendente dal rendering: [PR #1, fase C](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1#issuecomment-8225463843),
archiviata in [summary.json](../phase_c/results/summary.json).
Nessuna nuova inferenza, modifica di pipeline o pubblicazione di immagini.
Le figure originali restano su Drive.

## 1. Verifica numerica

Le accuratezze sono quelle stampate nei pannelli (arrotondate a un decimale)
e si riferiscono agli stessi punti trasferiti validi, non a tutti i punti
della scansione. Il saldo esatto è corrette − danneggiate; Δ accuracy in
punti percentuali = 100 × saldo / supporto.

| Seq. | Frame | Passato | Supporto | Source (%) | Fixed (%) | Geometry (%) | G − S (pp) | G − F (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 09 | 133 | 125 | 16.394 | 42,0 | 40,4 | 44,2 | +2,13 | +3,72 |
| 09 | 174 | 164 | 10.534 | 38,2 | 65,5 | 55,2 | +16,94 | −10,30 |
| 10 | 176 | 164 | 9.299 | 43,1 | 30,6 | 38,4 | −4,72 | +7,72 |
| 10 | 060 | 048 | 7.826 | 42,3 | 62,2 | 55,3 | +12,92 | −6,90 |

| Seq./frame | Corrette vs Source | Danneggiate vs Source | Saldo vs Source | Corrette vs Fixed | Danneggiate vs Fixed | Saldo vs Fixed |
|---|---:|---:|---:|---:|---:|---:|
| 09/133 | 2351 | 2002 | +349 | 1471 | 861 | +610 |
| 09/174 | 2472 | 688 | +1784 | 379 | 1464 | −1085 |
| 10/176 | 1099 | 1538 | −439 | 1100 | 382 | +718 |
| 10/060 | 1763 | 752 | +1011 | 326 | 866 | −540 |

Tutti gli otto saldi coincidono esattamente con il JSON pubblicato.
Per ciascun frame esistono conteggi interi di predizioni corrette
compatibili simultaneamente con gli otto saldi complessivi, il
supporto e le tre percentuali arrotondate mostrate (rispettivamente
4, 4, 2, 2 possibili valori iniziali). Non è possibile identificare
univocamente i conteggi assoluti dalle sole cifre arrotondate.
Non sono disponibili i dati punto-per-punto: non si ricostruiscono
confusion matrix o ECE per frame dai PNG.

## 2. Osservazioni visive sui quattro frame

- **09/133 — caso favorevole a Geometry.** La scena mostra una fascia
  stradale orizzontale con una diramazione verso y positivo. Le correzioni
  rispetto a Fixed sono concentrate soprattutto sul bordo della
  diramazione e nella zona centrale, con un gruppo di punti dannosi
  anche sul bordo inferiore. Le tre mappe semantiche sono globalmente
  simili; il miglioramento è localizzato, non una ricostruzione dell'intera
  scena. Geometry supera Source e Fixed, ma danneggia 2002 punti che
  Source classificava correttamente.
- **09/174 — caso favorevole a Fixed.** Le modifiche si concentrano
  lungo i bordi della strada, in particolare nella fascia inferiore
  vicino al sensore. Il confronto con Source contiene un'ampia
  concentrazione verde in tale fascia, mentre Geometry vs Fixed
  mostra più rosso, anche lungo il bordo superiore. Geometry migliora
  chiaramente Source ma conserva meno correzioni rispetto a Fixed:
  l'attenuazione del trasferimento può essere eccessiva quando questo
  è utile. Il nesso causale resta un'interpretazione, non dimostrato
  dalle sole immagini.
- **10/176 — caso di trasferimento negativo rispetto a Source.** In
  corrispondenza della regione centrale e della diramazione verso y
  positivo, l'overlay Geometry vs Source contiene gruppi rossi
  evidenti, mentre rispetto a Fixed appaiono anche correzioni verdi.
  La mappa GT presenta una zona giallo/arancio nella diramazione
  che viene rappresentata in gran parte in tonalità blu/verde nelle
  predizioni. Il risultato è compatibile con errori di classificazione
  ai confini semantici, non prova un errore di posa o moto di un oggetto.
  Geometry limita il danno di Fixed ma non ripristina la qualità Source.
- **10/060 — miglioramento su Source ma non su Fixed.** Nella metà
  superiore si osserva una vasta zona azzurra (terrain) nella ground
  truth, predetta in gran parte verde (vegetation) nei tre metodi.
  Geometry non risolve il disaccordo esteso. Le correzioni e i danni
  del trasferimento sono concentrati nella regione centrale, vicino
  ai bordi stradali. Il saldo positivo vs Source non implica
  risoluzione dell'errore semantico strutturale; Fixed conserva un
  vantaggio locale netto.

Le osservazioni sono limitate alla proiezione dall'alto. Non sono
disponibili le quote o le coppie per punto necessarie per distinguere
con certezza errore di posa, occlusione, disallineamento verticale,
moto indipendente o errore iniziale del modello. Non si può attribuire
il risultato a KISS-ICP rispetto a KITTI: i pannelli usano un solo
backend geometrico. Le figure non visualizzano direttamente la
calibrazione; il miglioramento ECE è documentato nelle tabelle
aggregate, non inferito dal colore dei punti.

## 3. Valutazione grafica e utilizzo in tesi

- Titoli/frame, predecessori, supporti, assi LiDAR, coordinate in metri,
  ground truth, tre metodi, overlay e legenda a sette classi sono presenti.
- Stessa inquadratura ±60 m nei sei pannelli di ogni caso, proporzioni
  uguali e colori coerenti. La regione visibile non limita il
  denominatore delle accuratezze o dei saldi.
- Avvertenza grafica: le etichette dell'asse x della riga superiore sono
  troppo vicine ai titoli inferiori; non inserirle troppo piccole nella
  tesi. Molto spazio vuoto soprattutto nei frame 09/133 e 10/176;
  un inset omogeneo della regione centrale e maggiore spaziatura o
  assi condivisi migliorerebbero la leggibilità. Non si modifica il
  rendering originale in questa revisione. Nei PDF originali (non
  esaminati) i livelli punti sono rasterizzati secondo il renderer.
- Il verde/rosso indica correzione/danno solo negli overlay finali:
  non va confuso con i colori semantici dei pannelli superiori.
  Associare ai colori anche i saldi numerici e la legenda.
- Proposta per il corpo della tesi: 09/133 (vantaggio rispetto a
  entrambi) e 10/176 (vantaggio relativo a Fixed ma perdita rispetto
  a Source); includere la tabella completa e gli altri due pannelli
  in appendice. Alternativamente tutti e quattro a pagina intera.
  Gli esempi sono estremi deterministici, non rappresentativi né
  selezionati a posteriori per la loro estetica.

**Didascalia 09/133.** Vista dall'alto della segmentazione semantica del
frame 133, sequenza 09 (predecessore 125). Geometry migliora l'accuracy
sui punti trasferiti rispetto a Source (+2,13 pp) e Fixed (+3,72 pp), con
modifiche localizzate in prossimità delle regioni di transizione stradale.

**Didascalia 09/174.** Frame 174, sequenza 09 (predecessore 164). La fusione
geometrica migliora Source (+16,94 pp) ma perde accuratezza rispetto
a Fixed (−10,30 pp), mostrando il compromesso tra attenuazione e
conservazione di trasferimenti utili.

**Didascalia 10/176.** Frame 176, sequenza 10 (predecessore 164).
Geometry migliora Fixed (+7,72 pp) ma rimane inferiore a Source
(−4,72 pp); la mitigazione delle modifiche dannose non elimina
il trasferimento negativo rispetto alla previsione originale.

**Didascalia 10/060.** Frame 060, sequenza 10 (predecessore 048).
Geometry migliora Source (+12,92 pp) ma non Fixed (−6,90 pp).
Una regione terrain nella ground truth resta in gran parte
classificata come vegetation, evidenziando il limite locale
della propagazione.

Nota comune: verde = precedentemente errato e ora corretto,
rosso = precedentemente corretto e ora errato. Conteggi su tutti i
punti trasferiti validi della scansione; visualizzazione ±60 m.
I quattro frame sono selezionati come estremi del saldo Geometry − Fixed
nelle rispettive sequenze; non permettono inferenze statistiche.

## 4. Provenienza delle immagini

Cartella Drive: `GCRA/thesis_phase_c_v1/757b5b6df1b5a56d09bf1a9d07a02d142b509994/`.
SHA-256 dei PNG ricevuti e ispezionati (non confrontati con un hash
indipendente di Drive):

| File | SHA-256 |
|---|---|
| 09_highest_delta_133.png | 5d3aa32278e4e80bbf746b49429889de87c85be2e270b706756862dc8d7d14f8 |
| 09_lowest_delta_174.png | ca45494f0200acb347f7d94e22483b9b4687d29c71b8e0440be7957bd8e397a3 |
| 10_highest_delta_176.png | 626e12838f66c72a51f1d279645db1f2ae4edaeebfeaeadb5f07693e13d0dee6 |
| 10_lowest_delta_060.png | aa5cb73e08db162bf02a862d05af1d4667fe42b7497081701a33f4ab9ef073d7 |

Le figure non sono state modificate né caricate su GitHub. Vengono
archiviati solo testo e conteggi aggregati.
