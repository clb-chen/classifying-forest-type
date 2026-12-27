from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from util import preprocess
from classification_methods import (multinomial_logistic_regression as lr,
                                    trees, knn)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def evaluate(model, name, X_train, X_test, y_train, y_test):
    y_pred = model.predict(X_test)
    print(f"====== {name} ====== \n"
          f"Training Accuracy: {model.score(X_train, y_train):.4f} \n"
          f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f} \n"
          f"F1 Score: {f1_score(y_test, y_pred, average='macro'):.4f}")
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    # plt.savefig(f'../Plots/Confusion Matrices/{name}_cm.png')
    
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, cv = preprocess.get_splits()

    lr_models = lr.fit_lr(X_train, y_train, cv)
    tree_models = trees.fit_trees(name='Decision Tree', X_train=X_train, y_train=y_train, cv=cv)
    forest_models = trees.fit_trees(name='Random Forest', X_train=X_train, y_train=y_train, cv=cv)
    knn_models =  knn.fit_knn(X_train, y_train, cv)

    all_models = {
        **lr.fit_lr(X_train, y_train, cv),
        **trees.fit_trees(name='Decision Tree', X_train=X_train, y_train=y_train, cv=cv),
        **trees.fit_trees(name='Random Forest', X_train=X_train, y_train=y_train, cv=cv),
        **knn.fit_knn(X_train, y_train, cv)
    }

    results = pd.DataFrame(columns=['method', 'model', 'train_acc', 'test_acc', 'f1_score'])

    for i, (name, model) in enumerate(all_models.items()):
        evaluate(model, name, X_train, X_test, y_train, y_test)
        results.loc[i] = [name.split(' - ')[0], name,
                          model.score(X_train, y_train),
                          accuracy_score(y_test, model.predict(X_test)),
                          f1_score(y_test, model.predict(X_test), average='macro')]

    print(results.head(9))

    for metric in ['train_acc', 'test_acc', 'f1_score']:
        plt.figure()
        p = sns.barplot(data=results, hue="method", x="model", y=metric,
                        order=results.sort_values(metric).model)
        for container in p.containers:
            p.bar_label(container,
                        labels=[f'{value:.4f}' for value in container.datavalues])
        p.set_xlabel('Classification Model')
        p.set_title(f'{metric} Performance')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        fig = p.get_figure()
        fig.savefig(f'../Plots/Comparisons/{metric}_perf.png')