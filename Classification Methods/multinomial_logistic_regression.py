from util import preprocess, fit
from sklearn.linear_model import LogisticRegression

def fit_lr(X_train, y_train, cv):
    init_lr = fit.untuned(X_train, y_train, LogisticRegression(random_state=1, alpha=0.0, max_iter=1000,
                                                                 class_weight='balanced'))
    def_lr = fit.untuned(X_train, y_train, LogisticRegression(random_state=1, max_iter=2000,
                                                                class_weight='balanced'))
    lr_grid = [
        {"model__alpha": [0.0], "model__solver": ["lbfgs"]},  # l1_ratio with no effect when alpha=0
        {"model__l1_ratio": [0.0, 0.5, 1.0],                  # 0 gives L2-penalty, 1 gives L1-penalty, inbetween gives Elastic-Net penalty
        "model__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 0.2, 0.3,
                        0.5, 0.7, 1.0, 10.0, 100.0, 1000.0],
        "model__solver": ["auto"]},
        ]
    final_lr = fit.tuned(def_lr, X_train, y_train, cv, lr_grid)

    lr_models = {"LR - Initial Unregularized": init_lr,
                 "LR - Default L2": def_lr,
                 "LR - Final Tuned": final_lr}
    return lr_models

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, cv = preprocess.get_splits()
    lr_models = fit_lr(X_train, y_train, cv)
