import joblib
import os
import time

def testar_modelo_tcc():
    if not os.path.exists('modelo_fake_news.pkl'):
        print("Erro: Execute 'treinar_modelo.py' primeiro.")
        return

    print("Carregando modelo SGDC...")
    modelo = joblib.load('modelo_fake_news.pkl')
    
    print("\n" + "="*60)
    print("   DETECTOR DE FAKE NEWS - SGDC (TCC)")
    print("="*60)
    print("Digite 'sair' para encerrar.")

    while True:
        texto = input("\n>>> Notícia: ")
        if texto.lower().strip() == 'sair': break
        if not texto.strip(): continue

        # O SGD com 'modified_huber' permite predict_proba
        try:
            probs = modelo.predict_proba([texto])[0]
            chance_real = probs[0] * 100
            chance_fake = probs[1] * 100
            
            print("-" * 40)
            if chance_fake > 50:
                print(f"❌ CLASSIFICAÇÃO: FAKE NEWS")
                print(f"   Confiança do Modelo: {chance_fake:.2f}%")
            else:
                print(f"✅ CLASSIFICAÇÃO: REAL")
                print(f"   Confiança do Modelo: {chance_real:.2f}%")
            print("-" * 40)
            
        except AttributeError:
            # Caso mude o loss para 'hinge' no futuro, predict_proba para de funcionar
            pred = modelo.predict([texto])[0]
            res = "FAKE NEWS" if pred == 1 else "REAL"
            print(f"Resultado: {res}")

if __name__ == "__main__":
    testar_modelo_tcc()