import numpy as np
class NeuralNetwork:
	def __init__(self, X, y, mean_train, std_train):
		self.X = X 
		self.y = y
		self.mean_train = mean_train
		self.std_train = std_train
		self.W1 = np.array([[0.9, 0.3, 0.3, 0.8],  
		[0.9, 0.2,0.5, -0.8],  
		[-0.4, 0.7, 0.3,0.4]])  
		self.b1 = np.array([0.2, 0.3,0.8, 0.9])  
		self.W2 = np.array([[0.2],  
		[0.3],  
		[0.7],  
		[0.6]])  
		self.b2 = np.array([0.7])  
	def ReLU(self, x):
		return np.maximum(0, x)  
	def Sigmoid(self, x):  
		return 1/(1  + np.exp(-x))  
	def forward(self, x = None, y = None):
		if x is None:
			x = self.X
		if y is None:
		  y = self.y
		self.Z1 = x @ self.W1 + self.b1  
		self.A1 = self.ReLU(self.Z1)  
		self.Z2 = self.A1 @ self.W2 + self.b2  
		self.prediction = self.Sigmoid(self.Z2) 
		eps = 1e-15
		prediction = np.clip(self.prediction, eps, 1 - eps)
		self.Loss = -np.mean(y * np.log(prediction) +
    (1 - y) * np.log(1 - prediction))
		return self.prediction, self.Loss
	def backward(self, X_batch = None, y_batch = None):
		if X_batch is None:
			X_batch = self.X
		if y_batch is None:
			y_batch = self.y
		a = X_batch.shape
		m = a[0]
		
		dZ2 = self.prediction - y_batch
		self.dW2 = (1/m) * (self.A1.T @ dZ2)
		self.db2 = (1/m) * (np.sum(dZ2, axis = 0))  
		dA1 = dZ2 @ self.W2.T  
		dZ1 = dA1 * (self.Z1 > 0)
		self.dW1 = (1/m) * (X_batch.T @ dZ1)
		self.db1 = (1/m)*np.sum(dZ1, axis = 0)
 
	def update(self):
			  learning_rate = 0.1  
			  self.W1 -= learning_rate * self.dW1 
			  self.b1 -= learning_rate * self.db1  
			  self.W2 -= learning_rate * self.dW2 
			  self.b2 -= learning_rate * self.db2  
	def predict(self, X):
		z1 = X @ self.W1 + self.b1
		A1 = self.ReLU(z1)
		z2 = A1 @ self.W2 + self.b2
		predict = self.Sigmoid(z2)
		return predict
	def validate(self, X_valid, y_valid):
		prediction, loss = self.forward(X_valid, y_valid)
		return prediction, loss
	def save_weights(self):
		return (self.W1.copy(),
		self.b1.copy(),
		self.W2.copy(),
		self.b2.copy())
	def load_weights(self, weights):
		w1, b1, w2, b2 = weights
		self.W1 = w1
		self.b1 = b1
		self.W2 = w2
		self.b2 = b2
	def train(self, X_valid = None, y_valid = None):
		if X_valid is None:
			X_valid = self.X
		if y_valid is None:
			y_valid = self.y
		patience = 3
		counter = 0
		best_weights = self.save_weights()
		best_loss = float("inf")
		for epoch in range(1000):
			X, y = shuffle(self.X, self.y)
			X_batches = mini_batches(X)
			y_batches = mini_batches(y)
			for batch_X, batch_y in zip(X_batches, y_batches):
				
				self.forward(batch_X, batch_y)
				self.backward(batch_X, batch_y)
				self.update()
			if epoch % 100 == 0:
				predict, valid_loss = self.validate(X_valid, y_valid)
				print("epoch:", epoch)
				print("valid_loss", valid_loss)
				if valid_loss < best_loss:
						counter = 0
						best_loss = valid_loss
						best_weights = self.save_weights()
				else:
					counter += 1
					if counter == patience:
						break
		self.load_weights(best_weights)
		print("best_loss:", best_loss)
	def save_model(self):
		np.savez("model.npz",
		W1 = self.W1,
		b1 = self.b1,
		W2 = self.W2,
		b2 = self.b2,
		mean_train = self.mean_train,
		std_train = self.std_train)
	def load_model(self):
		data = np.load("model.npz")
		self.W1 = data["W1"]
		self.b1 = data["b1"]
		self.W2 = data["W2"]
		self.b2 = data["b2"]
		self.mean_train = data["mean_train"]
		self.std_train = data["std_train"]
		
		
		
def Accuracy(prediction, y_true, t = 0.5):
		a = prediction >= t
		correct = a.astype(int) == y_true
		return np.sum(correct) / len(y_true)*100




def create_data():
    X = np.array([
        [0.90, 0.85, 0.80],
        [0.20, 0.15, 0.30],
        [0.75, 0.80, 0.70],
        [0.40, 0.35, 0.30],
        [0.88, 0.92, 0.90],
        [0.25, 0.20, 0.15],
        [0.60, 0.70, 0.65],
        [0.35, 0.45, 0.40],
        [0.95, 0.90, 0.98],
        [0.10, 0.25, 0.20],
        [0.72, 0.78, 0.82],
        [0.50, 0.55, 0.45],
        [0.82, 0.76, 0.84],
        [0.18, 0.22, 0.28],
        [0.67, 0.74, 0.71],
        [0.30, 0.40, 0.35],
        [0.91, 0.88, 0.86],
        [0.27, 0.33, 0.31],
        [0.79, 0.81, 0.77],
        [0.42, 0.48, 0.46]
    ])

    y = np.array([
        [1],
        [0],
        [1],
        [0],
        [1],
        [0],
        [1],
        [0],
        [1],
        [0],
        [1],
        [0],
        [1],
        [0],
        [1],
        [0],
        [1],
        [0],
        [1],
        [0]
    ])

    return X, y
  
def shuffle(X, y):
    indices = np.arange(len(X))
    np.random.shuffle(indices)

    X = X[indices]
    y = y[indices]

    return X, y


def split_data(X, y):
    train_size = int(len(X) * 0.6)
    valid_end = train_size + (len(X) - train_size) // 2

    X_train = X[:train_size]
    X_valid = X[train_size:valid_end]
    X_test = X[valid_end:]

    y_train = y[:train_size]
    y_valid = y[train_size:valid_end]
    y_test = y[valid_end:]

    return (
        X_train,
        X_valid,
        X_test,
        y_train,
        y_valid,
        y_test
    )
def mini_batches(data, batch_size = 4):
	start = 0
	end = batch_size
	while start < len(data):
		yield data[start:end]
		start += batch_size
		end += batch_size
	

def Normalize(X, mean_train, std_train):
	return (X - mean_train) / std_train


def main():

    X, y = create_data()

    X, y = shuffle(X, y)
    

    X_train, X_valid, X_test, \
    y_train, y_valid, y_test = split_data(X, y)
    mean_train = np.mean(X_train, axis=0)
    std_train = np.std(X_train, axis = 0)
    Nm_Xtrain = Normalize(X_train, mean_train, std_train)
    Nm_Xvalid = Normalize(X_valid, mean_train, std_train)
    Nm_Xtest = Normalize(X_test, mean_train, std_train)
    

    model = NeuralNetwork(Nm_Xtrain, y_train, mean_train, std_train)

    model.train()

    prediction = model.predict(Nm_Xtest)

    accuracy = Accuracy(prediction, y_test)

    print("Prediction:")
    print(prediction)

    print("Test Accuracy:")
    print(accuracy)
    model.save_model()

if __name__ == "__main__":
    main()
