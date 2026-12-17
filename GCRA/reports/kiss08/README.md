# Audit CPU delle pose della sequenza 08

Esperimento esplorativo su 000000–000199, baseline GitHub 89ec488. Nessuna inferenza semantica o modifica alla pipeline. Le pose stimate in kiss_lidar_to_world.txt sono matrici 3×4 per riga in coordinate LiDAR, incompatibili con il lettore delle pose camera senza conversione.

## Dati e metodo

Archivi [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) data_odometry_velodyne.zip, data_odometry_calib.zip e data_odometry_poses.zip. Verifica CRC dei membri ZIP e SHA-256 dei file estratti. Controllare sha256.json per distinguere questi input da altri prodotti di posa distribuiti con SemanticKITTI. I file Drive non sono stati verificati direttamente.

XYZI float32 little-endian, intensità esclusa. Tempi di frame crescenti, intervallo medio 103,90 ms. Nessun timestamp per punto. [KISS-ICP](https://arxiv.org/abs/2209.15397) 1.2.3 con correzione scansione del lettore KITTI ufficiale, deskew disattivato, un thread di registrazione, singola mappa incrementale. Due esecuzioni CPU hanno prodotto file di pose identici. Tre test unitari superati. La seconda esecuzione ha replicato solo l'odometria.

Tr porta dal LiDAR alla camera. Posa KITTI LiDAR = inv(Tr) @ P_camera @ Tr. Controllati SE(3), lettore KISS e parser GCRA. Differenza massima assoluta tra elementi dei due parser inferiore a 0,00002. Trasformazione A = inv(P_t) @ P_s per KITTI e B analoga per KISS. Scarto da inv(A) @ B, norma della traslazione e angolo principale. Stesse 185 coppie verificate contro find_past_frame_idx di GCRA, ricerca a ritroso fino a 45 frame per almeno 10 m, ripiego a 15 frame. Le coppie dipendono ancora da KITTI.

Overlap diretto = frazione dei punti attuali con almeno un vicino della sorgente trasformata entro 0,30 m. Nuvole grezze identiche per le due pose. Media non pesata sulle coppie. La regione near_far limita la sorgente a r < 20 m e il target a r > 25 m. Mancano filtri di confidenza, classi e voto dei cinque vicini.

| Misura | KITTI | KISS-ICP |
|---|---:|---:|
| Overlap globale | 27,88% | 73,21% |
| Overlap near_far | 2,57% | 6,01% |
| Media delle mediane 1-NN globali | 2,277 m | 0,140 m |
| Overlap con t da 15 a 99 | 0,59% | 68,84% |
| Overlap con t da 100 a 199 | 51,08% | 76,92% |

Overlap maggiore con KISS su 185/185 coppie globali e 175/185 near_far. Mediana e P95 degli scarti relativi pari a 1,022 e 8,617 m, 0,167° e 0,318°. Scarto finale rispetto all'origine comune 14,56 m e 1,25°. Nessuna delle due traiettorie costituisce un riferimento indipendente per questa analisi.

## Diagnostica successiva all'osservazione

La componente z di A[:3,3] − B[:3,3] nel LiDAR target pesa per l'87,52% sulla somma dei quadrati delle tre componenti. Sostituendo solo A[2,3] con B[2,3] l'overlap medio raggiunge 63,72%. È un controllo per coppia privo di garanzia di coerenza di traiettoria. La suddivisione temporale è descrittiva. Verificare quota, sincronizzazione e provenienza delle pose con una fonte indipendente prima di diagnosticare errori KITTI.

Le coppie sovrapposte sono correlate e l'odometria usa le stesse scansioni della misura. Oggetti mobili e campionamento possono influenzare i vicini. I dati non dimostrano maggiore accuratezza assoluta, mIoU o calibrazione. Completare prima l'ablation TTA con alpha 0,2/0,4/0,6/0,8, ECE e accordo semantico. Poi incrociare pose e TTA a modello fisso, confrontando maschere comuni e native, anche oltre 25 m. Riservare una sequenza indipendente e verificare separatamente il campionamento senza KITTI.

## Riproduzione

In Colab CPU eseguire scripts/kiss08.ipynb o scripts/kiss_colab.py dal branch di lavoro. Richiede autorizzazione Drive. Ogni avvio crea una nuova cartella in MyDrive/GCRA/pose_audits. Se times.txt manca viene annotata l'assenza del controllo temporale. Il file progress.json viene aggiornato ogni dieci frame. Una disconnessione richiede la riesecuzione dall'inizio per ricostruire la mappa. Il launcher Colab non è stato eseguito nel runtime Google.

Da GCRA/scripts con Python 3.12 isolato, ROOT contenente velodyne, calib.txt e poses.txt, OUT inesistente, eseguire

```bash
python -m pip install -r ../reports/kiss08/requirements.txt
python -m unittest test_validate_kiss
python validate_kiss.py "$ROOT" "$OUT"
python vertical.py "$ROOT" "$OUT"
python control.py "$ROOT" "$OUT"
```

pairs.csv aggrega le misure di progress.json e la colonna di controllo di control.csv. summary.json riporta le differenze KISS meno KITTI e il conteggio dei delta positivi. components.csv usa KITTI meno KISS per le coordinate.
