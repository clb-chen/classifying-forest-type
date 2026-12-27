from sklearn.metrics import accuracy_score, f1_score
from util import preprocess
from classification_methods import (multinomial_logistic_regression as lr,
                                    classification_tree as ctree)

def evaluate(model, name, X_train, X_test, y_train, y_test):
    y_pred = model.predict(X_test)
    print(f"====== {name} ====== \n"
          f"Training Accuracy: {model.score(X_train, y_train):.4f} \n"
          f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f} \n"
          f"F1 Score: {f1_score(y_test, y_pred, average='macro'):.4f}")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, cv = preprocess.get_splits()

    lr_models = lr.fit_lr(X_train, y_train, cv)
    tree_models = ctree.fit_tree(X_train, y_train, cv)

    all_models = {
        **lr.fit_lr(X_train, y_train, cv),
        **ctree.fit_tree(X_train, y_train, cv),
    }

    for name, model in all_models.items():
        evaluate(model, name, X_train, X_test, y_train, y_test)
