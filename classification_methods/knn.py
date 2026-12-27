from util import preprocess, fit
from sklearn import neighbors

def fit_knn(X_train, y_train, cv):
    init_knn = fit.untuned(X_train, y_train, neighbors.KNeighborsClassifier())

    knn_grid = [
        {"model__n_neighbors": list(range(1, 22, 2)),
        "model__weights": ['uniform', 'distance', None],
        "model__algorithm": ['auto', 'ball_tree', 'kd_tree', 'brute'],
        "model__metric": ['minkowski', 'euclidean', 'manhattan'],
        },
    ]
    final_knn = fit.tuned(init_knn, X_train, y_train, cv, knn_grid)

    knn_models = {f"KNN - Default": init_knn,
                  f"KNN - Final Tuned": final_knn}
    return knn_models

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, cv = preprocess.get_splits()
    knn_models = fit_knn(X_train, y_train, cv)
