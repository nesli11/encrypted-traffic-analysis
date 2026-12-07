from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_models(seed):
    return {
        # Makaledeki baseline'lar (Weka default ayarlarına yakın)
        "KNN": make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=1)),
        "DecisionTree": DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2,
                                               random_state=seed),
        # Ensemble modeller
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                 tree_method="hist", random_state=seed, n_jobs=-1),
    }