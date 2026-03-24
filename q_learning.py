import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, KBinsDiscretizer
from sklearn.metrics import mean_squared_error, mean_absolute_error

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

    def discretize_state(self, state_features):
        state_index = 0
        multiplier = 1
        for i, val in enumerate(state_features):
            state_index += int(val) * multiplier
            multiplier *= self.n_states_per_feature[i]
        return state_index

    def choose_action(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.randint(0, self.n_actions)
        else:
            return np.argmax(self.q_table[state, :])

    def update_q_table(self, state, action, reward, next_state):
        best_next_action = np.argmax(self.q_table[next_state, :])
        td_target = reward + self.gamma * self.q_table[next_state, best_next_action]
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.lr * td_error

    def decay_exploration(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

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

    def predict(self, X_discrete):
        predictions = []
        for state in X_discrete:
            action = np.argmax(self.q_table[state, :])
            predictions.append(action)
        return np.array(predictions)

def load_and_preprocess_data():
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    X = df.drop('MedHouseVal', axis=1)
    y = df['MedHouseVal']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()
    return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled, scaler_y

def discretize_features(X_train, X_test, y_train, y_test, n_bins=10):
    discretizer_x = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
    discretizer_y = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
    X_train_disc = discretizer_x.fit_transform(X_train).astype(int)
    X_test_disc = discretizer_x.transform(X_test).astype(int)
    y_train_disc = discretizer_y.fit_transform(y_train.reshape(-1, 1)).flatten().astype(int)
    y_test_disc = discretizer_y.transform(y_test.reshape(-1, 1)).flatten().astype(int)
    return X_train_disc, X_test_disc, y_train_disc, y_test_disc, discretizer_y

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

def main():
    X_train, X_test, y_train, y_test, scaler_y = load_and_preprocess_data()
    n_bins = 8
    X_train_disc, X_test_disc, y_train_disc, y_test_disc, discretizer_y = discretize_features(X_train, X_test, y_train, y_test, n_bins=n_bins)
    n_unique_states = n_bins ** X_train.shape[1]
    n_actions = n_bins
    X_train_states = calculate_state_index(X_train_disc, n_bins)
    X_test_states = calculate_state_index(X_test_disc, n_bins)
    ql_model = QLearningRegressor(n_states=n_unique_states, n_actions=n_actions, learning_rate=0.1, discount_factor=0.9, exploration_rate=1.0, exploration_decay=0.9995, min_exploration=0.05)
    ql_model.fit(X_train_states, y_train_disc, episodes=50000)
    y_pred_disc = ql_model.predict(X_test_states)
    bin_centers = discretizer_y.bin_edges_[0]
    bin_centers = 0.5 * (bin_centers[:-1] + bin_centers[1:])
    y_pred_continuous = bin_centers[y_pred_disc]
    y_test_continuous = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    mse = mean_squared_error(y_test_continuous, y_pred_continuous)
    mae = mean_absolute_error(y_test_continuous, y_pred_continuous)
    rmse = np.sqrt(mse)
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"Ultimo valore di epsilon: {ql_model.epsilon:.4f}")

if __name__ == "__main__":
    main()