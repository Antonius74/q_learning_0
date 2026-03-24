# Q-Learning: Spiegazione Didattica

## 1. Introduzione e Teoria

### Cos'è il Q-Learning?

Il Q-Learning è un algoritmo di **apprendimento per rinforzo** che permette a un "agente" di imparare a prendere decisioni ottimali attraverso l'esperienza. Immagina di essere in un labirinto: non conosci la strada per l'uscita, ma provi diversi percorsi. Quando trovi l'uscita, impari che quel percorso è buono. Q-Learning formalizza questo processo di apprendimento.

### Come funziona?

L'algoritmo mantiene una **tabella Q** (Q-table) che memorizza per ogni "stato" possibile e per ogni "azione" possibile un valore numerico chiamato **valore Q**. Questo valore rappresenta quanto è buona quell'azione in quello stato.

La formula fondamentale dell'aggiornamento è:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \cdot [r + \gamma \cdot \max_{a'} Q(s', a') - Q(s, a)]
$$

Dove:
- $s$ è lo stato attuale
- $a$ è l'azione scelta
- $r$ è la ricompensa ricevuta
- $s'$ è il nuovo stato
- $\alpha$ è il tasso di apprendimento (learning rate)
- $\gamma$ è il fattore di sconto (discount factor)

### Esempio pratico per principianti

Immagina di insegnare a un robot a regolare la temperatura di una stanza:
- **Stato**: temperatura attuale (fredda, giusta, calda)
- **Azione**: aumentare, diminuire o mantenere la temperatura
- **Ricompensa**: +10 se la temperatura è perfetta, -5 se è scomoda

Inizialmente il robot prova a caso. Se aumenta la temperatura quando è già calda, riceve una ricompensa negativa e impara a non farlo più. Dopo molti tentativi, la tabella Q conterrà i valori ottimali per ogni combinazione stato-azione.

## 2. Dati Utilizzati (Input/Output)

### Dataset California Housing

Lo script utilizza il dataset **California Housing**, che contiene informazioni sui valori delle case in California negli anni '90.

#### Caratteristiche del dataset (Input):
- **8 features numeriche** per ogni distretto:
  1. `MedInc`: Reddito mediano nel distretto
  2. `HouseAge`: Età mediana delle case
  3. `AveRooms`: Numero medio di stanze per abitazione
  4. `AveBedrms`: Numero medio di camere da letto
  5. `Population`: Popolazione del distretto
  6. `AveOccup`: Occupazione media delle abitazioni
  7. `Latitude`: Latitudine del distretto
  8. `Longitude`: Longitudine del distretto

- **Dimensione**: 20.640 osservazioni totali
- **Esempio numerico grezzo**:
  ```
  MedInc: 8.3252
  HouseAge: 41.0
  AveRooms: 6.984
  AveBedrms: 1.0238
  Population: 322.0
  AveOccup: 2.555
  Latitude: 37.88
  Longitude: -122.23
  ```

#### Target (Output):
- `MedHouseVal`: **Valore mediano delle case** nel distretto (in centinaia di migliaia di dollari)
- Intervallo tipico: da 0.15 a 5.0 (cioè da $15.000 a $500.000)

## 3. Analisi del Codice

### Struttura Generale
Il codice implementa un **QLearningRegressor** che usa il Q-Learning per problemi di regressione, trasformando un problema continuo in uno discreto.

### Parte 1: Preprocessing dei Dati

```python
def load_and_preprocess_data():
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    X = df.drop('MedHouseVal', axis=1)
    y = df['MedHouseVal']
```

Qui carichiamo il dataset e separiamo le features (X) dal target (y).

```python
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

Dividiamo i dati: 80% per il training, 20% per il test.

```python
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()
```

Standardizziamo i dati: sottraiamo la media e dividiamo per la deviazione standard. Questo mette tutte le features sulla stessa scala.

### Parte 2: Discretizzazione

Poiché Q-Learning lavora con stati discreti, dobbiamo trasformare i valori continui in categorie.

```python
def discretize_features(X_train, X_test, y_train, y_test, n_bins=10):
    discretizer_x = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
    discretizer_y = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
```

Creiamo due discretizzatori: uno per le features (X) e uno per il target (y). Ogni feature viene divisa in `n_bins` intervalli uguali.

```python
    X_train_disc = discretizer_x.fit_transform(X_train).astype(int)
    X_test_disc = discretizer_x.transform(X_test).astype(int)
    y_train_disc = discretizer_y.fit_transform(y_train.reshape(-1, 1)).flatten().astype(int)
    y_test_disc = discretizer_y.transform(y_test.reshape(-1, 1)).flatten().astype(int)
```

Trasformiamo i dati continui in indici interi da 0 a `n_bins-1`.

### Parte 3: Calcolo degli Indici di Stato

Con 8 features e 8 bin per feature, abbiamo $8^8 = 16.777.216$ stati possibili. Dobbiamo mappare ogni combinazione di feature a un indice unico.

```python
def calculate_state_index(X_disc, n_bins):
    state_indices = []
    n_features = X_disc.shape[1]
    for row in X_disc:
        idx = 0
        multiplier = 1
        for i in range(n_features):
            idx += row[i] * multiplier
            multiplier *= n_bins
        state_indices.append(idx)
    return np.array(state_indices)
```

Questa funzione converte un vettore di feature discrete in un singolo numero. È come convertire un numero in base 8: ogni feature è una cifra.

**Esempio**: se abbiamo 3 features con valori [2, 5, 1] e 8 bin:
$$
\text{indice} = 2 \times 8^0 + 5 \times 8^1 + 1 \times 8^2 = 2 + 40 + 64 = 106
$$

### Parte 4: Classe QLearningRegressor

#### Inizializzazione
```python
class QLearningRegressor:
    def __init__(self, n_states, n_actions, learning_rate=0.1, discount_factor=0.95, exploration_rate=1.0, exploration_decay=0.995, min_exploration=0.01):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.epsilon_decay = exploration_decay
        self.epsilon_min = min_exploration
        self.q_table = np.zeros((n_states, n_actions))
```

- `n_states`: numero totale di stati possibili ($8^8$ nel nostro caso)
- `n_actions`: numero di azioni possibili (8, corrispondenti ai bin del target)
- `lr` ($\alpha$): quanto velocemente imparare dalle nuove esperienze
- `gamma` ($\gamma$): quanto valutare le ricompense future rispetto a quelle immediate
- `epsilon`: probabilità di esplorare (scegliere a caso) invece di sfruttare
- `q_table`: la tabella Q, inizializzata a zeri

#### Scelta dell'Azione
```python
    def choose_action(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.randint(0, self.n_actions)
        else:
            return np.argmax(self.q_table[state, :])
```

Con probabilità `epsilon` sceglie un'azione a caso (esplorazione), altrimenti sceglie l'azione con il valore Q più alto per quello stato (sfruttamento).

#### Aggiornamento della Tabella Q
```python
    def update_q_table(self, state, action, reward, next_state):
        best_next_action = np.argmax(self.q_table[next_state, :])
        td_target = reward + self.gamma * self.q_table[next_state, best_next_action]
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.lr * td_error
```

Implementa esattamente la formula di aggiornamento Q-Learning:

$$
\text{td\_target} = r + \gamma \cdot \max_{a'} Q(s', a')
$$

$$
\text{td\_error} = \text{td\_target} - Q(s, a)
$$

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \cdot \text{td\_error}
$$

#### Training
```python
    def fit(self, X_discrete, y_discrete, episodes=10000):
        for episode in range(episodes):
            idx = np.random.randint(0, len(X_discrete))
            state = X_discrete[idx]
            action = self.choose_action(state)
            predicted_value = action
            true_value = y_discrete[idx]
            reward = -abs(predicted_value - true_value)
            next_state = X_discrete[np.random.randint(0, len(X_discrete))]
            self.update_q_table(state, action, reward, next_state)
            self.decay_exploration()
```

Per ogni episodio:
1. Sceglie un esempio random dal dataset
2. Sceglie un'azione (predizione) per quello stato
3. Calcola la ricompensa: negativa della differenza assoluta tra predizione e valore vero
4. Sceglie un "prossimo stato" random (semplificazione)
5. Aggiorna la tabella Q
6. Riduce `epsilon` per esplorare meno col tempo

La ricompensa è calcolata come:

$$
r = -|a - y|
$$

Dove $a$ è l'azione scelta (predizione) e $y$ è il valore vero discretizzato.

#### Predizione
```python
    def predict(self, X_discrete):
        predictions = []
        for state in X_discrete:
            action = np.argmax(self.q_table[state, :])
            predictions.append(action)
        return np.array(predictions)
```

Per predire, sceglie sempre l'azione con il valore Q più alto (sfruttamento completo, `epsilon = 0`).

### Parte 5: Addestramento e Valutazione

```python
def main():
    # ... preprocessing e discretizzazione ...
    
    n_unique_states = n_bins ** X_train.shape[1]  # 8^8 = 16.777.216
    n_actions = n_bins  # 8
    
    ql_model = QLearningRegressor(n_states=n_unique_states, n_actions=n_actions, 
                                  learning_rate=0.1, discount_factor=0.9, 
                                  exploration_rate=1.0, exploration_decay=0.9995, 
                                  min_exploration=0.05)
```

Creiamo il modello con 16.7 milioni di stati e 8 azioni possibili.

```python
    ql_model.fit(X_train_states, y_train_disc, episodes=50000)
```

Addestriamo per 50.000 episodi. Nota: con 16.7 milioni di stati e solo 50.000 episodi, esploriamo solo una piccola frazione dello spazio degli stati.

```python
    y_pred_disc = ql_model.predict(X_test_states)
    
    # Convertiamo le predizioni discrete in valori continui
    bin_centers = discretizer_y.bin_edges_[0]
    bin_centers = 0.5 * (bin_centers[:-1] + bin_centers[1:])
    y_pred_continuous = bin_centers[y_pred_disc]
```

Le predizioni sono indici di bin (0-7). Li convertiamo nei valori centrali dei bin originali.

#### Metriche di Valutazione

```python
    mse = mean_squared_error(y_test_continuous, y_pred_continuous)
    mae = mean_absolute_error(y_test_continuous, y_pred_continuous)
    rmse = np.sqrt(mse)
```

- **MSE** (Mean Squared Error): errore quadratico medio
  $$
  \text{MSE} = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2
  $$

- **RMSE** (Root Mean Squared Error): radice dell'MSE, nella stessa unità del target

- **MAE** (Mean Absolute Error): errore assoluto medio
  $$
  \text{MAE} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|
  $$

### Considerazioni sull'Implementazione

1. **Problema di Scala**: Con 16.7 milioni di stati, la tabella Q occupa $16.7M \times 8 \times 8$ bytes ≈ 1 GB di memoria. In pratica, molti stati non vengono mai visitati.

2. **Scelta del Prossimo Stato**: Nell'implementazione, il "prossimo stato" è scelto random invece che essere lo stato effettivo successivo. Questo è una semplificazione.

3. **Ricompensa Semplice**: La ricompensa è solo l'errore negativo. In problemi più complessi, la funzione di ricompensa potrebbe essere più sofisticata.

4. **Esplorazione vs Sfruttamento**: Il parametro `epsilon` bilancia tra provare nuove azioni (esplorazione) e usare quelle che sembrano migliori (sfruttamento). Decresce col tempo per sfruttare di più man mano che si impara.

Questa implementazione dimostra come il Q-Learning, tipicamente usato per problemi di controllo (come giochi o robotica), possa essere adattato per problemi di regressione attraverso la discretizzazione.