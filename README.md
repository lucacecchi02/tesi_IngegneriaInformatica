# Analisi e confronto di strategie per la misurazione dell'importanza delle feature per il riconoscimento spiegabile della qualità di produzione industriale

Repository contenente il codice e la documentazione relativi alla **Tesi di Laurea Triennale in Ingegneria Informatica** (Università di Pisa, Dipartimento di Ingegneria dell'Informazione - DII, A.A. 2023/2024).

* **Candidato:** Luca Cecchi
* **Relatori:** Ing. Antonio Luca Alfeo, Prof. Mario G.C.A. Cimino

---

## Panoramica del Progetto

Nel contesto dell'**Industria 4.0**, integrare l'Intelligenza Artificiale nei processi produttivi richiede che le predizioni dei modelli siano trasparenti e comprensibili per gli operatori tecnici. Questo lavoro propone una pipeline di **Machine Learning** ed **Explainable Artificial Intelligence (XAI)** per:
1. Ottimizzare e addestrare modelli di classificazione su dati tabulari.
2. Spiegare le decisioni del modello utilizzando tecniche globali/semi-locali e locali.
3. Confrontare le diverse strategie di spiegazione per verificare l'ipotesi di ricerca: *"le feature con maggiori variazioni (tra dato originale e controfattuale) sono quelle più importanti per il modello"*.

---

## Casi di Studio e Dataset

1. **Mobilità Urbana (Dataset di prova)**
   * Dati sul traffico registrati nel 2015 a Manhattan (`hotspotUrbanMobility-1.csv`, `hotspotUrbanMobility-2.csv`, `hotspotUrbanMobility-New.csv`).
   * **Obiettivo:** classificazione in 3 cluster (*giorni lavorativi*, *prefestivi*, *festivi*).
   * **Preprocessing:** rimozione della colonna costante `h24`, filtraggio delle istanze anomale (`Anomalous == 1`), split 75% training / 25% testing.

2. **Produzione Industriale (Caso studio principale)**
   * Dati provenienti da macchinari per la produzione di carta igienica (Körber Tissue), forniti in formato `.xlsx`.
   * **Obiettivo:** classificazione in 3 classi di qualità (colonna `media_secco_cat`) basate sulla **bulkiness** (spessore/morbidezza della carta).
   * **Preprocessing:** rimozione della prima colonna non informativa, `LabelEncoder` sulle variabili categoriali, split 75% training / 25% testing e normalizzazione in $[0, 1]$ tramite `MinMaxScaler`.

---

## Metodologia e Tecniche XAI

### Modelli e Ottimizzazione
Sono stati confrontati diversi classificatori (`Random Forest`, `MLP`, `AdaBoost`, `Decision Tree / CART`, `Naive Bayes`, `SVM`) tramite **10-fold Cross-Validation** e ricerca degli iperparametri con `GridSearchCV`.

In entrambi i casi di studio, **Random Forest** è risultato il modello con le prestazioni migliori:
* **Mobilità Urbana:** `n_estimators=50`, `max_depth=None`, `max_leaf_nodes=None` — Accuratezza media: **1.0000** ($\pm 0.0000$)
* **Industria:** `n_estimators=150`, `max_depth=10`, `max_leaf_nodes=None` — Accuratezza media: **0.8181**

### Tecniche di Spiegazione (XAI)
* **Globali / Semi-locali:**
  * *Feature Importance* (riduzione dell'impurità di Gini)
  * *Permutation Importance*
  * *SHAP* (valori di Shapley mediati su tutte le classi)
* **Locali:**
  * *CounterfactualProto* (Alibi): controfattuali guidati dai prototipi con supporto di un Autoencoder Keras (`32 -> 16 -> 32`, attivazioni ReLU/Sigmoid, optimizer `Adam`, loss `MSE`) e variante con KD-Tree.
  * *AnchorTabular* (Alibi): estrazione di regole decisionali sufficienti (*if-then*) ad alta precisione.

---

## Principali Risultati

* **Dataset di prova (Mobilità Urbana):** le feature serali (`h21`, `h22`, `h23`) e mattutine (`h6`) risultano le più impattanti in modo coerente tra le varie tecniche. L'ipotesi di ricerca è **in gran parte verificata**, pur emergendo alcune eccezioni con feature stabili presenti nelle regole Anchor.
* **Dataset industriale (Körber Tissue):** il confronto tra le variazioni dei controfattuali e le regole Anchor (analizzando 10 esempi casuali per ciascun cluster di *bulkiness*) mostra che in **8 esempi su 10 per ogni gruppo** le regole Anchor si basano su feature con variazioni molto basse o nulle (es. `tipo_carta`, `prod_num_veli`, `reel_allungamento_CD`, `reel_spessore`). L'ipotesi iniziale **non risulta quindi universale**: nel contesto industriale il modello tende ad "ancorarsi" su **feature più stabili** per garantire coerenza predittiva.

---

## Struttura del Codice

Il software è sviluppato in **Python** (Google Colab) ed è organizzato nelle seguenti funzioni principali:

* `preprocessing_mobility()` / `preprocessing_industry()`: caricamento, pulizia, encoding, scalatura e salvataggio dei set di train/test in CSV.
* `ottimizzazione_iperparametri()`: ricerca degli iperparametri ottimali per Random Forest e MLP tramite `GridSearchCV`.
* `importance()`: valutazione con 10-fold CV, visualizzazione del Decision Tree, calcolo e plot di Feature Importance, Permutation Importance e SHAP, e salvataggio del modello (`.joblib`).
* `genera_controfattuale_e_anchor_0()` / `genera_controfattuale_e_anchor_0_kdTree()`: test su singolo esempio (indice 0) con Autoencoder o KD-Tree.
* `genera_controfattuali_e_anchor(dataset)`: generazione su larga scala (10 esempi per cluster) e salvataggio in `results_fittato.pkl`.
* `plot_counterfactuals_e_anchor(dataset)`: visualizzazione grafica del confronto tra top-3 differenze controfattuali e regole Anchor.
* `create_and_print_tables(dataset)`: generazione e salvataggio delle tabelle riepilogative con le feature a variazione minima e relative regole Anchor.

---

## Requisiti e Librerie

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow alibi shap joblib
```

*(Nota: i dataset originali, in particolare il file industriale `.xlsx`, non sono inclusi nel repository per motivi di riservatezza.)*