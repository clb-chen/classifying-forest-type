from util import preprocess, fit
from sklearn import tree, ensemble

def fit_trees(name, X_train, y_train, cv):
    if name == 'Decision Tree':
        method = tree.DecisionTreeClassifier(random_state=1)
    else:
        method = ensemble.RandomForestClassifier(random_state=1)
    init = fit.untuned(X_train, y_train, method)

    grid = [
        {
            "model__max_depth": [3, 4, 5, 6, None],
            "model__min_samples_split": [2, 3, 4],
            "model__ccp_alpha": [0.0, 0.01, 0.02, 0.03, 0.05],
            "model__class_weight": [None, "balanced"],
        },
    ]
    final = fit.tuned(init, X_train, y_train, cv, grid)

    models = {f"{name} - Default": init,
              f"{name} - Final Tuned": final}
    return models

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, cv = preprocess.get_splits()
    tree_models = fit_trees(name='Decision Tree', X_train=X_train, y_train=y_train, cv=cv)
    forest_models = fit_trees(name='Random Forest', X_train=X_train, y_train=y_train, cv=cv)

