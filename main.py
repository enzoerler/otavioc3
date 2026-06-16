import os
import json
import random
import logging
import time
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq

# ============================================================================
# CONFIGURAÇÃO DE LOGGING
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('c3_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# CARREGAMENTO DE CREDENCIAIS
# ============================================================================
# Carrega .env do diretório atual
load_dotenv(dotenv_path='.env', override=True)
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    logger.error("GROQ_API_KEY não encontrada no .env")
    raise ValueError("Credenciais do Groq não configuradas")

client = Groq(api_key=api_key)
logger.info("Cliente Groq inicializado com sucesso")

# ============================================================================
# ETAPA 1: PIPELINE DA C2 (SIMULADO)
# ============================================================================
def executar_pipeline_c2():
    """
    Executa o pipeline de classificação da C2 (simulado com dados aleatórios).
    
    Simula uma rede neural MobileNet v2 que classifica imagens de alimentos.
    Retorna a classe detectada, nível de confiança e probabilidades para cada classe.
    
    Returns:
        dict: Contém 'classe_detectada', 'confianca' e 'probabilidades'
    """
    classes = ["Sushi", "Pizza", "Hamburguer", "Sorvete"]
    probs = [round(random.uniform(0, 1), 4) for _ in classes]
    total = sum(probs)
    probs = [round(p / total, 4) for p in probs]
    top = classes[probs.index(max(probs))]
    
    resultado = {
        "classe_detectada": top,
        "confianca": max(probs),
        "probabilidades": dict(zip(classes, probs))
    }
    logger.info(f"C2 Pipeline executado: classe={top}, confiança={max(probs)}")
    return resultado

# ============================================================================
# ETAPA 2: SERIALIZAÇÃO E ENGENHARIA DE PROMPT
# ============================================================================
def construir_prompt(resultado_c2):
    """
    Constrói o prompt para a LLM baseado no resultado da C2.
    
    Args:
        resultado_c2 (dict): Resultado do pipeline da C2
        
    Returns:
        str: Prompt formatado para a LLM
    """
    payload = json.dumps(resultado_c2, ensure_ascii=False, indent=2)
    
    prompt = f"""Analise os dados de classificação de alimentos abaixo, produzidos por uma rede neural MobileNet v2.
Aponte a classe detectada, avalie o nível de confiança e dê uma recomendação sobre a qualidade da predição.

DADOS DA CLASSIFICAÇÃO:
{payload}

RESPONDA COM:
1. Resumo da classificação
2. Análise do nível de confiança
3. Padrões observados nas probabilidades
4. Recomendação de qualidade (Excelente/Bom/Aceitável/Revisar)
5. Sugestões de melhoria (se aplicável)"""
    
    return payload, prompt

# ============================================================================
# ETAPA 3: INTEGRAÇÃO COM GROQ
# ============================================================================
def chamar_llm(resultado_c2, payload, prompt):
    """
    Chama a LLM via Groq com tratamento robusto de erros.
    
    Args:
        resultado_c2 (dict): Resultado da C2
        payload (str): Dados serializados em JSON
        prompt (str): Prompt construído
        
    Returns:
        dict: Contém 'analise', 'tokens', 'latencia' ou None em caso de erro
    """
    try:
        logger.info("Iniciando chamada à LLM via Groq...")
        tempo_inicio = time.time()
        
        resposta = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "Você é um especialista em visão computacional e sistemas de reconhecimento de imagens. Forneça análises técnicas e objetivas."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,  # Temperatura baixa para respostas mais determinísticas
            max_tokens=500,
        )
        
        tempo_decorrido = time.time() - tempo_inicio
        analise = resposta.choices[0].message.content
        
        # Extrai informações de tokens e latência
        tokens_input = resposta.usage.prompt_tokens
        tokens_output = resposta.usage.completion_tokens
        tokens_total = resposta.usage.total_tokens
        
        logger.info(f"LLM respondeu com sucesso | Latência: {tempo_decorrido:.2f}s | Tokens: {tokens_total}")
        
        return {
            "analise": analise,
            "tokens_input": tokens_input,
            "tokens_output": tokens_output,
            "tokens_total": tokens_total,
            "latencia_segundos": round(tempo_decorrido, 2)
        }
        
    except Exception as e:
        logger.error(f"Erro ao chamar LLM: {str(e)}")
        return None

# ============================================================================
# ETAPA 4: APRESENTAÇÃO DO RESULTADO
# ============================================================================
def exibir_resultado(resultado_c2, payload, resposta_llm):
    """
    Exibe o resultado final de forma estruturada e comparativa.
    
    Args:
        resultado_c2 (dict): Resultado da C2
        payload (str): Dados serializados
        resposta_llm (dict): Resposta da LLM com metadados
    """
    print("\n" + "="*80)
    print("PIPELINE C3 - ANÁLISE DE CLASSIFICAÇÃO DE ALIMENTOS")
    print("="*80)
    
    print("\n📊 [SAÍDA BRUTA DA C2 - DADOS DE CLASSIFICAÇÃO]")
    print("-" * 80)
    print(payload)
    
    if resposta_llm:
        print("\n🤖 [ANÁLISE GERADA PELA LLM VIA GROQ]")
        print("-" * 80)
        print(resposta_llm["analise"])
        
        print("\n📈 [MÉTRICAS DE PROCESSAMENTO]")
        print("-" * 80)
        print(f"  • Modelo utilizado: llama-3.3-70b-versatile")
        print(f"  • Tokens entrada: {resposta_llm['tokens_input']}")
        print(f"  • Tokens saída: {resposta_llm['tokens_output']}")
        print(f"  • Tokens totais: {resposta_llm['tokens_total']}")
        print(f"  • Latência: {resposta_llm['latencia_segundos']}s")
        print(f"  • Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        print("\n⚠️  Falha ao obter análise da LLM. Verifique os logs para detalhes.")
    
    print("\n" + "="*80 + "\n")

# ============================================================================
# FLUXO PRINCIPAL
# ============================================================================
if __name__ == "__main__":
    logger.info("="*80)
    logger.info("INICIANDO PIPELINE C3")
    logger.info("="*80)
    
    try:
        # Executa C2
        resultado_c2 = executar_pipeline_c2()
        
        # Constrói prompt
        payload, prompt = construir_prompt(resultado_c2)
        
        # Chama LLM
        resposta_llm = chamar_llm(resultado_c2, payload, prompt)
        
        # Exibe resultado
        exibir_resultado(resultado_c2, payload, resposta_llm)
        
        logger.info("Pipeline C3 executado com sucesso")
        
    except Exception as e:
        logger.error(f"Erro crítico na execução do pipeline: {str(e)}", exc_info=True)
        print(f"\n❌ Erro crítico: {str(e)}")
        exit(1)