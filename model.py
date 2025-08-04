from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_squared_error
from sklearn import svm
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import pickle

# import the data required
dataframe = pd.read_csv(r"covid1.csv")
data = dataframe.values

dataframe.drop('risk factor',  axis=1)
print(dataframe)
X, y = data[:, 0:24], data[:, -1]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=0)
clf = svm.SVC(kernel='linear')

clf.fit(X_train, y_train)


pickle.dump(clf, open('model.pkl', 'wb'))
