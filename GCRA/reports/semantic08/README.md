# Confronto delle pose su 08

## Misura CPU conclusa

Su 23.358.158 punti validi complessivi, i 185 target accoppiati contengono 2.883.990 punti validi oltre 25 m. Per ciascuno si cerca il vicino più prossimo nella sorgente entro 20 m dal sensore al tempo sorgente. Si considera valido un vicino a distanza inferiore a 30 cm con etichetta valida. Accordo nelle sette classi GCRA. Punti aggregati prima del rapporto.

| Posa | Vicini validi | Frazione target | Accordo nativo | Accordo sui 63.920 comuni |
|---|---:|---:|---:|---:|
| KITTI | 74.148 | 2,571% | 93,405% | 93,917% |
| KISS-ICP | 232.328 | 8,056% | 97,098% | 97,936% |
| SuMa | 224.985 | 7,801% | 98,083% | 98,786% |

Etichette ufficiali da entrambi i lati. Assenti modello, filtro di confidenza, voto dei 5 vicini e fusione. Il primo audit geometrico usava una media delle frazioni per coppia prima del filtro semantico. Solo 1.534 punti comuni provengono dai target 15–99. SuMa è la traiettoria di annotazione e può beneficiare di tale dipendenza. Le coppie sono correlate. Nessuna conclusione sulla mIoU.

Riproduzione in GCRA con NumPy, SciPy e PyYAML, indicando la sequenza, lo ZIP ufficiale delle label e una cartella nuova.

```bash
python scripts/semantic08.py "$ROOT" reports/kiss08 "$LABEL_ZIP" utils/_resources/semantic-kitti.yaml "$OUT"
```

## Protocollo GPU da eseguire

In Colab T4 eseguire con %run scripts/run_colab_t4.py dal checkout desiderato. Richiede il proprio archivio gcra-base.tar.gz e checkpoint originale fidati in MyDrive/GCRA. La build usa gcc-11, CUDA 11.7.1 da redistrib_11.7.1.json NVIDIA, MinkowskiEngine 0.5.4 compilato a O1 per sm75. Wheel e pesi convertiti vengono conservati in gpu_cache_v1. Log, manifest, conteggi per frame e results.json in gpu_runs per commit. Rieseguire lo stesso checkout per riprendere. La ripresa riusa i conteggi già scritti, può ricalcolare inferenze precedenti e non garantisce identità bit a bit GPU. L'esecuzione riguarda un solo commit. Nessun aggiornamento automatico a codice successivo.

L'accesso facoltativo del notebook al segreto Colab GCRA_PR_TOKEN abilita la pubblicazione sulla PR pubblica #1 di sole metriche aggregate al completamento. Usare un token limitato alla repository con permesso di scrittura Issues. Senza segreto i risultati restano su Drive.

Confronto a modello fisso tra source, TTA, propagation e GCRA per ciascuna posa, usando lo stesso campionamento KITTI verificato contro il loader. Viste singole e alpha KITTI 0,2/0,4/0,6 con interpolazione lineare della fusione fissa 0,8. La mIoU include tutte le predizioni valide prima di applicare la soglia alle pseudo-label. ECE su 15 intervalli. transferred indica la maschera nativa, before la previsione senza trasferimento sulla medesima maschera, common_pose l'intersezione delle tre pose a TTA fissata, common l'intersezione anche tra condizioni TTA. Controllare prima la replica di source, TTA e KITTI rispetto al commit ed7bf8c. Non scegliere iperparametri finali su questa porzione.
