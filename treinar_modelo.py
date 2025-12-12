import pandas as pd
import nltk
import joblib
import io
import requests
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# ==============================================================================
# 1. CONFIGURAÇÃO
# ==============================================================================
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Baixando stopwords...")
    nltk.download('stopwords')

# Remove negações das stopwords (Essencial para SGDC entender contexto negativo)
stopwords_pt = nltk.corpus.stopwords.words('portuguese')
negacoes = ['não', 'nem', 'nunca', 'jamais', 'nada', 'sem']
stopwords_corrigidas = [p for p in stopwords_pt if p not in negacoes]

# ==============================================================================
# 2. ENGENHARIA DE DADOS (Mantendo a estratégia de Vacina e Fatiamento)
# ==============================================================================
def obter_dados_extras():
    """Injeção de conhecimento geral para cobrir lacunas do dataset antigo."""
    extras = [
        # Verdades
        ("Cientistas da NASA confirmam que a Terra é redonda e gira em torno do sol", 0),
        ("A Terra não é plana, ela é um esferoide oblato", 0),
        ("Água é fundamental para a saúde e hidratação do corpo", 0),
        ("O Brasil é o país do futebol e ganhou a copa do mundo", 0),
        ("Vacinas funcionam e protegem contra doenças graves", 0),
        ("Exercícios físicos ajudam a prevenir problemas cardíacos", 0),
        ("O arroz e feijão é um prato típico brasileiro", 0),
        
        # Fakes
        ("Cientistas confirmam que a Terra é plana e a NASA mente", 1),
        ("A Terra é plana e o governo esconde a borda do mundo", 1),
        ("Água com limão cura câncer e diabetes instantaneamente", 1),
        ("O governo proíbiu o uso de bíblias nas escolas hoje", 1),
        ("Decreto secreto vai confiscar a poupança amanhã compartilhe", 1),
        ("Chip chinês será implantado na população via vacina", 1),
        ("Urgente o exército vai tomar o poder amanhã", 1)
    ]
    return pd.DataFrame(extras, columns=['text', 'label'])

def preparar_dados(df, tamanho_fatia=50):
    print(f"   -> Processando dados (Data Augmentation + Vacina)...")
    novos_textos, novas_labels = [], []
    
    for texto, label in zip(df['text'], df['label']):
        palavras = texto.split()
        novos_textos.append(texto)
        novas_labels.append(label)
        
        # Fatiamento apenas para notícias Reais (para ensinar que verdade pode ser curta)
        if label == 0 and len(palavras) > tamanho_fatia * 1.5:
            for i in range(0, len(palavras) - tamanho_fatia, tamanho_fatia):
                fatia = palavras[i : i + tamanho_fatia]
                if len(fatia) >= 15:
                    novos_textos.append(" ".join(fatia))
                    novas_labels.append(label)

    df_expandido = pd.DataFrame({'text': novos_textos, 'label': novas_labels})
    
    # Vacina (Peso x40)
    df_vacina = obter_dados_extras()
    df_vacina_reforco = pd.concat([df_vacina] * 40, ignore_index=True)
    df_expandido = pd.concat([df_expandido, df_vacina_reforco])
    
    # Balanceamento
    df_fake = df_expandido[df_expandido['label'] == 1]
    df_real = df_expandido[df_expandido['label'] == 0]
    
    menor = min(len(df_fake), len(df_real))
    
    df_fake_bal = resample(df_fake, replace=False, n_samples=menor, random_state=42)
    df_real_bal = resample(df_real, replace=False, n_samples=menor, random_state=42)
    
    print(f"      Base Final Balanceada: {menor} Fakes vs {menor} Reais")
    return pd.concat([df_fake_bal, df_real_bal])

def treinar_tcc_otimizado():
    print("\n" + "="*60)
    print("TREINAMENTO SGDC COM OTIMIZAÇÃO (GRID SEARCH)")
    print("="*60)
    
    # 1. Carregamento
    url = "https://raw.githubusercontent.com/roneysco/Fake.br-Corpus/master/preprocessed/pre-processed.csv"
    try:
        s = requests.get(url).content
        df = pd.read_csv(io.StringIO(s.decode('utf-8')))
        if 'preprocessed_news' in df.columns: df = df.rename(columns={'preprocessed_news': 'text', 'label': 'label'})
        df['label'] = df['label'].astype(str).str.strip().str.lower().map({'fake': 1, 'true': 0})
        df = df.dropna(subset=['text', 'label'])
        df['label'] = df['label'].astype(int)
        
        df = preparar_dados(df)

        X_train, X_test, y_train, y_test = train_test_split(
            df['text'], df['label'], test_size=0.15, random_state=42, stratify=df['label']
        )

        print("\nETAPA 2: BUSCANDO OS MELHORES HIPERPARÂMETROS...")
        print("(Isso vai testar várias combinações do SGDC para achar a melhor)")

        # Pipeline Base
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words=stopwords_corrigidas, strip_accents='unicode')),
            ('clf', SGDClassifier(random_state=42, n_jobs=-1))
        ])

        # A GRADE DE TESTES (GRID)
        # O computador vai testar todas essas combinações
        parametros = {
            # TF-IDF: Testar palavras vs caracteres, unigramas vs trigramas
            'tfidf__ngram_range': [(1, 3), (1, 4)],
            'tfidf__min_df': [2],
            'tfidf__max_df': [0.90, 0.95],
            
            # SGDC: Testar diferentes perdas e penalidades
            'clf__loss': ['modified_huber'], # Melhor para probabilidade
            'clf__penalty': ['l2', 'elasticnet'], # Elasticnet mistura L1 e L2 (pode ser melhor)
            'clf__alpha': [1e-4, 1e-5], # Testar regularização média e fina
            'clf__class_weight': [{1: 1.5, 0: 1.0}, {1: 2.0, 0: 1.0}] # Testar pesos agressivos
        }

        # Executa a busca (Pode demorar uns minutos)
        grid_search = GridSearchCV(pipeline, parametros, cv=3, n_jobs=-1, verbose=1, scoring='f1_macro')
        grid_search.fit(X_train, y_train)

        print(f"\n✅ Melhor configuração encontrada: {grid_search.best_params_}")
        
        # 3. Avaliação Final com o Modelo Campeão
        melhor_modelo = grid_search.best_estimator_
        y_pred = melhor_modelo.predict(X_test)
        
        print("\n" + "="*60)
        print("RESULTADOS FINAIS DO TCC")
        print("="*60)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        print(f"Acurácia (Accuracy):   {acc:.4f}")
        print(f"Precisão (Precision):  {prec:.4f}")
        print(f"Recall (Sensibilidade):{rec:.4f}")
        print(f"F1-Score:              {f1:.4f}")
        print("-" * 40)
        
        print("\nRELATÓRIO DETALHADO:")
        print(classification_report(y_test, y_pred, target_names=['REAL', 'FAKE']))

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        print("\nMATRIZ DE CONFUSÃO:")
        print(f"✅ Verdadeiro Negativo (Real -> Real): {tn}")
        print(f"✅ Verdadeiro Positivo (Fake -> Fake): {tp}")
        print(f"❌ Falso Positivo (Real -> Fake): {fp}")
        print(f"❌ Falso Negativo (Fake -> Real): {fn}")
        
        joblib.dump(melhor_modelo, 'modelo_fake_news.pkl')
        print("\nModelo SGDC Otimizado salvo com sucesso.")

    except Exception as e:
        print(f"Erro fatal: {e}")

if __name__ == "__main__":
    treinar_tcc_otimizado()