import pandas as pd
from pymongo import MongoClient
from xgboost import XGBClassifier
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle

# 1. Conectar no MongoDB (Mesmo banco do app.py)
client = MongoClient("mongodb://localhost:27017/")
db = client["cbmpe_db"]
colecao = db["ocorrencias"]

dados = list(colecao.find({}, {"_id": 0}))

if not dados:
    print("ERRO: O banco está vazio. Rode o app.py primeiro para gerar dados.")
    exit()

# 2. Preparar DataFrame
lista = []
for d in dados:
    lista.append({
        "idade": d["solicitante"]["idade"],
        "sexo": d["solicitante"]["sexo"],
        "bairro": d["bairro"],
        "tipo_ocorrencia": d["tipo_ocorrencia"] # Target
    })

df = pd.DataFrame(lista)

print("Amostra dos dados:")
print(df.head())

# 3. Separar Features (X) e Alvo (y)
X = df[["idade", "sexo", "bairro"]]
y = df["tipo_ocorrencia"]

# 4. Encoder do Alvo (Transforma 'Incêndio' em números 0, 1, 2...)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# 5. Pipeline de Pré-processamento
# Sexo e Bairro são categóricos -> OneHotEncoder
# Idade é numérica -> Passa direto
categorical_features = ["sexo", "bairro"]
numeric_features = ["idade"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

# Pipeline com XGBoost
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        objective='multi:softprob', # Para multiclasse
        eval_metric='mlogloss',
        use_label_encoder=False
    ))
])

# 6. Treinar o modelo
print("Treinando modelo XGBoost...")
pipeline.fit(X, y_encoded)

# 7. Salvar tudo (Pipeline + Label Encoder)
with open("model_cbmpe.pkl", "wb") as f:
    pickle.dump({
        "pipeline": pipeline,
        "label_encoder": label_encoder
    }, f)

print("Sucesso! Modelo salvo como 'model_cbmpe.pkl'.")
print("Agora você pode rodar o backend novamente e usar a rota /api/predizer_tipo")