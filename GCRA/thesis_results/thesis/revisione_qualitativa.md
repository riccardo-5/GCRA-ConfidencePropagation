# Revisione qualitativa — scheda per la tesi

Fonte numerica: [PR #1, fase C](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1#issuecomment-8225463843).
La revisione visiva non è ancora conclusa: i PNG/PDF non sono stati pubblicati
e restano su Drive. Nessuna interpretazione di oggetti/classi è stata dedotta
dai soli conteggi. Non si richiede alcuna nuova inferenza.

| Seq. | Frame | Caso | Geometry − Fixed | Geometry − Source | PNG atteso |
|---|---:|---|---:|---:|---|
| 09 | 133 | massimo | +610 | +349 | 09_highest_delta_133.png |
| 09 | 174 | minimo | −1085 | +1784 | 09_lowest_delta_174.png |
| 10 | 176 | massimo | +718 | −439 | 10_highest_delta_176.png |
| 10 | 060 | minimo | −540 | +1011 | 10_lowest_delta_060.png |

Saldi netti sullo stesso insieme di punti trasferiti validi; non sono
conteggi di sole correzioni. Il frame 10/176 è un caso importante perché
Geometry migliora Fixed ma peggiora Source; nei frame 09/174 e 10/060
avviene il contrario.

## Criteri di revisione da applicare a ogni pannello
- Controllare corrispondenza titolo/frame e leggibilità delle sette classi.
- Confrontare ground truth, Source, Fixed e Geometry, mantenendo scala
  e inquadratura identiche. Verificare che gli overlay verde/rosso siano
  coerenti con la legenda, senza inferire causalità da un colore.
- Localizzare le correzioni e i danni effettivamente visibili, distinguendo
  osservazione da ipotesi (ad es. mobili, occlusioni, geometria).
- Verificare visivamente che annotazioni e legenda non si sovrappongano;
  non confondere accuratezza sul trasferito con metrica globale.
- Specificare che la figura mostra ±60 m mentre il saldo è sui punti
  trasferiti validi senza ritaglio. I PDF contengono livelli punti
  rasterizzati, non sono interamente vettoriali.
- Conservare almeno un esempio favorevole e uno sfavorevole; se possibile
  mostrare tutti e quattro. Non scegliere in base all'estetica del risultato.

## Didascalia provvisoria
Confronto qualitativo di Source, Fixed e Geometry nel frame indicato,
con ground truth e overlay dei punti corretti (verde) e danneggiati
(rosso) da Geometry rispetto a Source e Fixed. Vista superiore LiDAR
con intervallo ±60 m. I saldi numerici sono calcolati sui punti validi
trasferiti dell'intera scansione. I frame sono selezionati come estremi
del saldo Geometry − Fixed, non come esempi rappresentativi.

## Recupero dei soli PNG (Colab CPU sufficiente)
Cartella di origine Drive:
`GCRA/thesis_phase_c_v1/757b5b6df1b5a56d09bf1a9d07a02d142b509994/`.
È sufficiente allegare i quattro PNG in chat, anche insieme in ZIP.
Non sono necessari NPZ, scansioni originali, checkpoint o token. Non
pubblicare immagini su GitHub senza autorizzazione esplicita.
