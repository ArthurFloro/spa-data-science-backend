from flask import Flask, jsonify, request, abort
from flask_cors import CORS
from pymongo import MongoClient
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import random
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__)
CORS(app)

MONGO_URI = "mongodb://localhost:27017/"
client = MongoClient(MONGO_URI)
db = client["cbmpe_db"] 
colecao = db["ocorrencias"] 

@dataclass
class Solicitante:
    sexo: str 
    idade: int

@dataclass
class Ocorrencia:
    data_ocorrencia: str
    tipo_ocorrencia: str
    bairro: str 
    prioridade: str 
    solicitante: Solicitante

    def to_dict(self):
        return {
            "data_ocorrencia": self.data_ocorrencia,
            "tipo_ocorrencia": self.tipo_ocorrencia,
            "bairro": self.bairro,
            "prioridade": self.prioridade,
            "solicitante": asdict(self.solicitante)
        }

def validar_json(data):
    try:
        sol = data["solicitante"]
        assert isinstance(sol, dict)
        assert all(k in sol for k in ("sexo", "idade"))
        datetime.fromisoformat(data["data_ocorrencia"])
        assert isinstance(data["tipo_ocorrencia"], str)
        assert isinstance(data["bairro"], str)
    except:
        return False
    return True

def gerar_dados_aleatorios(n=50):
    # Tipos de chamados comuns ao CBMPE
    tipos = ["Incêndio em Edificação", "Colisão Veicular", "Resgate de Animal", "Vazamento de Gás", "Atendimento Pré-Hospitalar", "Afogamento"]
    bairros = ["Boa Viagem", "Casa Amarela", "Recife Antigo", "Santo Amaro", "Várzea", "Pina", "Olinda (Centro)"]
    sexos = ["M", "F"]
    prioridades = ["Baixa", "Média", "Alta"]
    
    lista_ocorrencias = []
    base_date = datetime.now()
    
    for i in range(n):
        _bairro = random.choice(bairros)
        _tipo = random.choice(tipos)
        
        if _bairro in ["Boa Viagem", "Pina"] and random.random() > 0.7:
             _tipo = "Afogamento"
        
        data_oc = (base_date - timedelta(days=random.randint(0, 365))).date().isoformat()
        
        oc = Ocorrencia(
            data_ocorrencia=data_oc,
            tipo_ocorrencia=_tipo,
            bairro=_bairro,
            prioridade=random.choice(prioridades),
            solicitante=Solicitante(
                sexo=random.choice(sexos),
                idade=random.randint(18, 90)
            )
        )
        lista_ocorrencias.append(oc.to_dict())
    return lista_ocorrencias

@app.route('/api/ocorrencias', methods=['GET'])
def listar_ocorrencias():
    docs = list(colecao.find({}, {"_id": 0}))
    return jsonify(docs), 200

@app.route('/api/ocorrencias', methods=['POST'])
def criar_ocorrencia():
    data = request.get_json()
    if not data or not validar_json(data):
        abort(400, "JSON inválido ou campos faltando.")
    colecao.insert_one(data)
    return jsonify({"message": "Ocorrência registrada com sucesso"}), 201


@app.route('/api/dados_treino', methods=['GET'])
def dados_para_treino():
    docs = list(colecao.find({}, {"_id": 0}))
    lista = []
    for d in docs:
        sol = d.get("solicitante", {})
        lista.append({
            "idade": sol.get("idade"),
            "sexo": sol.get("sexo"),
            "bairro": d.get("bairro"),
            "tipo_ocorrencia": d.get("tipo_ocorrencia") 
        })
    return jsonify(lista), 200

def carregar_modelo():
    if not os.path.exists("model_cbmpe.pkl"):
        raise FileNotFoundError("Modelo não encontrado. Rode o script de treinamento primeiro.")
    with open("model_cbmpe.pkl", "rb") as f:
        data = pickle.load(f)
    return data["pipeline"], data["label_encoder"]

@app.route('/api/predizer_tipo', methods=['POST'])
def predizer_tipo():
    try:
        modelo, le = carregar_modelo()
   
        dados = request.get_json()
        
        input_data = {
            "idade": [dados.get("idade")],      
            "sexo": [dados.get("sexo")],
            "bairro": [dados.get("bairro")]
        }
        
        df = pd.DataFrame(input_data)
        
        y_pred_encoded = modelo.predict(df)[0]
        y_pred = le.inverse_transform([y_pred_encoded])[0]
        
        y_prob = modelo.predict_proba(df)[0]
        classes = le.classes_
        
        probs = {cls: float(p) for cls, p in zip(classes, y_prob)}
        
        return jsonify({
            "tipo_predito": y_pred,
            "probabilidades": probs
        }), 200

    except Exception as e:
        print("ERRO NO BACKEND:", str(e))
        import traceback
        traceback.print_exc() 
        return jsonify({"erro": str(e)}), 500
    
    
@app.route('/api/opcoes', methods=['GET'])
def opcoes():
    bairros = colecao.distinct("bairro")
    tipos = colecao.distinct("tipo_ocorrencia")
    return jsonify({"bairros": bairros, "tipos": tipos})

if __name__ == "__main__":
    if colecao.count_documents({}) == 0:
        print("Gerando ocorrências simuladas do CBMPE...")
        dados = gerar_dados_aleatorios(100)
        colecao.insert_many(dados)
        print(f"{len(dados)} ocorrências inseridas.")
    
    app.run(debug=True, port=5000)