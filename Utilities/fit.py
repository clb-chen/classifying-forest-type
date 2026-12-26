from util import preprocess
from sklearn.model_selection import GridSearchCV

def untuned(X_train, y_train, method):
    model = preprocess.std_pipeline(method)
    model.fit(X_train, y_train)
    return model

def tuned(base, X_train, y_train, cv, param_grid):
    grid_search = GridSearchCV(estimator=base, param_grid=param_grid, cv=cv, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    # print(grid_search.best_params_)
    model = grid_search.best_estimator_
    return model


