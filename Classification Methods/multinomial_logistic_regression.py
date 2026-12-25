from modules import preprocess
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV

def fit_models(X_train, y_train, alpha, max_iter):
    model = preprocess.std_pipeline(LogisticRegression(random_state=1, class_weight='balanced',
                                                       alpha=alpha, max_iter=max_iter))
    model.fit(X_train, y_train)
    return model

def active_feat(name, model):
    coefs = model.named_steps["model"].coef_
    active_features = np.any(coefs != 0, axis=0).sum()
    print(f"======= {name} ====== \n"
          f"{name}: kept {active_features} out of {coefs.shape[1]} predictors")

def evaluate_models(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f} \n"
          f"F1 Score: {f1_score(y_test, y_pred, average='macro'):.4f}")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, cv = preprocess.get_splits()

    init_model = fit_models(X_train, y_train, alpha=0.0, max_iter=1000)
    def_model = fit_models(X_train, y_train, alpha=1.0, max_iter=2000)

    param_grid = [
        {"model__alpha": [0.0], "model__solver": ["lbfgs"]},  # l1_ratio with no effect when alpha=0
        {"model__l1_ratio": [0.0, 0.5, 1.0],                  # 0 gives L2-penalty, 1 gives L1-penalty, inbetween gives Elastic-Net penalty
         "model__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 0.2, 0.3,
                          0.5, 0.7, 1.0, 10.0, 100.0, 1000.0],
         "model__solver": ["auto"],
         },
    ]
    grid_search = GridSearchCV(estimator=def_model, param_grid=param_grid, cv=cv, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    print(grid_search.best_params_)

    final_model = grid_search.best_estimator_

    models = {"Initial Unregularized Model": init_model,
              "Default L2 Model": def_model,
              "Final Tuned Model": final_model}
    for name, model in models.items():
        active_feat(name, model)
        evaluate_models(model, X_test, y_test)
