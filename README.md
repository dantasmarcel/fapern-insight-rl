# FAPERN Insight RL

Projeto desenvolvido para a disciplina de Aprendizado por Reforço.

## Objetivo

Aplicar Q-Learning para aprender automaticamente a melhor configuração de um pipeline RAG.

## Tecnologias

- Python
- Q-Learning
- Gymnasium (ambiente customizado)
- LangChain
- ChromaDB
- Sentence Transformers
- OpenAI GPT-5 Mini
- CrossEncoder

## Estrutura

rag/
rl/
main.py

## Espaço de Estados

- Pergunta Curta
- Pergunta Média
- Pergunta Longa

## Espaço de Ações

- Top-K = 4
- Top-K = 6
- Top-K = 8
- Com/Sem Reranker

## Reward

A recompensa considera:

- Tempo de execução
- Número de documentos recuperados
- Penalidade pelo uso do reranker

## Algoritmo

Q-Learning

## Autor

Marcel Dantas
