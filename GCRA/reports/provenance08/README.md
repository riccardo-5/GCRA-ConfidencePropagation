# Sequenza 08 · Verifica della discrepanza verticale

Risultato esplorativo su 200 frame, senza modifiche alla baseline. L'anomalia compare già nella navigazione Raw. I controlli stereo sostengono una discrepanza di quota nella soluzione di navigazione per il tratto iniziale. La causa fisica e l'accuratezza assoluta restano aperte.

## Identità e sincronizzazione

Il [devkit Odometry](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_odometry.zip) identifica 08 con 2011_09_30_drive_0028, da 1100 a 5170 inclusi. Usati 1100–1299. I 200 tempi camera Raw relativi differiscono da times.txt al massimo di 4,976 microsecondi. Tutti i trigger cadono nella rispettiva scansione. Tempo nominale LiDAR meno camera da −6,155 a −4,543 ms, OXTS meno camera da −4,899 a +4,935 ms. Numero e sequenza delle intensità coincidono esattamente su sei scansioni Raw e Odometry (0,15,30,40,99,199). Odometry ha già compensazione di moto, quindi le XYZ possono differire.

Con offset interi da −3 a +3 tra traiettorie normalizzate KITTI e OXTS sui frame 3–196, la mediana dello scarto di posizione è minima a zero (0,0455 m contro 1,073 e 1,085 m a ±1). Nessuna evidenza di slittamento di un frame. Nessuna interpolazione sub-frame.

## Geometria e provenienza

La baseline legge data_odometry_poses.zip, membro dataset/poses/08.txt. Le [pose di annotazione SemanticKITTI](https://semantic-kitti.org/dataset.html) derivano da SuMa e sono distinte. Tr = R_rect_00 × T_camera_da_velo in coordinate omogenee, verificata con errore massimo per elemento 4,46e-14. Per KITTI e SuMa si usa inv(Tr) P_camera Tr. Per [OXTS](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_raw_data.zip) si applicano Mercatore locale con scala alla prima latitudine del segmento, quota, Rz Ry Rx e normalizzazione. Con C da IMU a LiDAR si ottiene C inv(P0) Pi inv(C).

Sulle 185 coppie già fissate, scarto mediano di traslazione KITTI–OXTS 0,0355 m, KITTI–SuMa 1,0313 m, KISS–SuMa 0,0680 m. Scarto angolare mediano KISS–SuMa 0,438° contro 0,0098° KITTI–OXTS. OXTS verifica la provenienza numerica, con probabile dipendenza dalle pose ufficiali. SuMa e KISS condividono il LiDAR. Al frame 100 il delta di altitudine OXTS è +16,914 m. La z nel LiDAR iniziale vale +16,344 m KITTI, +16,342 m OXTS, −0,534 m SuMa e −0,555 m KISS. La quota geodetica e la z locale sono grandezze distinte.

## Controllo indipendente con immagini stereo Raw rettificate

Quattro coppie diagnostiche scelte a posteriori, aggiuntive rispetto al protocollo delle 185 coppie. SIFT, ratio 0,75, errore epipolare <1 px, disparità >8 px. Triangolazione P0/P1, PnP RANSAC a 2 px con raffinamento LM. Nessuna inizializzazione da OXTS o LiDAR. La calibrazione è condivisa. La colonna inversa usa triangolazione al secondo frame e successiva inversione. Tutti i valori sono componenti z in metri di inv(P_target) P_source nel LiDAR target.

| Coppia | Stereo | Inversa | Inlier diretti | KITTI | OXTS | SuMa | KISS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0→15 | −0,242 | −0,408 | 19/29 | −2,800 | −2,783 | −0,247 | −0,200 |
| 20→30 | −0,028 | −0,028 | 109/121 | −1,884 | −1,885 | −0,049 | −0,048 |
| 30→40 | +0,005 | +0,001 | 135/151 | −1,843 | −1,844 | −0,008 | +0,005 |
| 40→50 | +0,006 | +0,002 | 97/113 | −1,801 | −1,804 | −0,002 | −0,006 |

Tra 30 e 40 la quota OXTS aumenta di 1,823 m e la velocità verticale mediana è 1,625 m/s contro 1,012 m/s orizzontali. La stima stereo diretta ha residuo mediano 0,319 px. Il valore millimetrico non implica precisione millimetrica. Su 0→15 il supporto è debole e la differenza tra direzioni è 0,166 m. Il proxy del suolo in results.txt confronta fasce locali diverse e non identifica uno spostamento assoluto. Possibili oggetti mobili, correlazione temporale e selezione delle coppie limitano la generalizzabilità. Nessuna correzione z applicata. Nessuna conclusione sulla mIoU.

## Replica

In una nuova cartella locale con supporto ai file sparsi, curl e Python 3.12 isolato, impostare D alla cartella di questo report e ROOT alla sequenza 08 con times.txt. Il precedente staging Drive può omettere times.txt, presente in data_odometry_calib.zip. R contiene i risultati del primo audit.

```bash
R="$D/../kiss08"
python -m pip install -r "$R/requirements.txt" opencv-python-headless==4.10.0.84
python "$D/fetch08.py"
sha256sum -c "$D/inputs.sha256"
python "$D/check08.py" "$ROOT" "$R"
```

Gli input sono stati estratti dagli archivi ufficiali via richieste HTTP Range e verificati con CRC ZIP. Il downloader consolidato è stato ricontrollato sui byte locali con 28 hash coincidenti. z08.csv e results.txt riportano l'esecuzione CPU. Nessun dato grezzo incluso.
