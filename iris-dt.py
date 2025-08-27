import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix

import dagshub
dagshub.init(repo_owner='leonmoraes17', repo_name='mlflow-dagshub-demo', mlflow=True)


mlflow.set_tracking_uri('https://dagshub.com/leonmoraes17/mlflow-dagshub-demo.mlflow')

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

#define the parameters
max_depth =5


#apply mlflow
mlflow.set_experiment('iris_dt')  # tracking api functions. local machine 'iris-dt' is name of experiement so it does not go in DEFAULT experiement folder on mlops UI
with mlflow.start_run():
    dt = DecisionTreeClassifier(max_depth=max_depth)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    
    #what you want to log
    mlflow.log_metric('accuracy', accuracy)
    mlflow.log_param('max depth', max_depth)
    # mlflow.log_param('n_estimators', n_estimartors)

    mlflow.log_artifact(__file__)
    # mlflow.sklearn.log_model(dt, "decision Tree")
    mlflow.set_tag('author', 'leon')
    mlflow.set_tag('model', 'decisiontree')

    print(accuracy)