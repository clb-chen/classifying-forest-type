from util import preprocess, fit
from sklearn import tree

def fit_tree(X_train, y_train, cv):
    init_tree = fit.untuned(X_train, y_train, tree.DecisionTreeClassifier(random_state=1))

    tree_grid = [
        {
            "model__max_depth": [3, 4, 5, 6, None],
            "model__min_samples_split": [2, 3, 4],
            "model__ccp_alpha": [0.0, 0.01, 0.02, 0.03, 0.05],
            "model__class_weight": [None, "balanced"],
        },
    ]
    final_tree = fit.tuned(init_tree, X_train, y_train, cv, tree_grid)

    tree_models = {"Decision Tree - Default Tree": init_tree,
                 "Decision Tree - Final Tuned": final_tree}
    return tree_models

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, cv = preprocess.get_splits()
    tree_models = fit_tree(X_train, y_train, cv)

